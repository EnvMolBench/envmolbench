from hyperopt import hp
import numpy as np
# Define the search space for hyperparameters

# N-dataset

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: Antibacterial activity_C_cleaned
# 样本数量: 2838 (大型)
# 类别不平衡比例: 负样本 : 正样本 ≈ 9.14 : 1 (严重不平衡)
# 基线表现: 非常严重的过拟合，不加权时 Recall/F1 极低。
#
# 策略: 大型数据集+非常严重过拟合+严重不平衡 -> 强力控制过拟合 + 强制类别加权
# ==========================================================================

HYPER_PARAMS_Antibacterial_activity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
        "RandomForestClassifier": {
            # 树数量: 通用范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_anti", 100, 1500, 50),
            # 深度: 默认 None。非常严重过拟合，强力控制，上限设为中低。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_anti", 4, 10, 1),
            # 分裂所需样本数: 默认 2。大幅提高下限以强力抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_anti", 10, 40, 2),
            # 叶节点所需样本数: 默认 1。大幅提高下限以强力抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_anti", 5, 30, 2),
            # 特征采样: 探索不同比例
            "max_features": hp.choice("max_features_rf_clf_desc_anti", ['sqrt', 'log2', 0.5, 0.7]),
            # class_weight: RF 支持。严重不平衡，强制使用 'balanced'。
            'class_weight': hp.choice('cw_rf_clf_desc_anti', ['balanced']),
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
            # 树数量: 通用范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_anti", 100, 1500, 50),
            # 深度: 默认 6。非常严重过拟合，强力控制，上限设为中低。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_anti", 3, 8, 1),
            # 学习率: 宽泛对数范围
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_anti", np.log(0.005), np.log(0.2)),
            # 子采样: 探索不同比例
            'subsample': hp.uniform("subsample_xgb_clf_desc_anti", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_anti", 0.6, 1.0),
            # gamma: 默认 0。提高下限以增强正则化。
            'gamma': hp.uniform("gamma_xgb_clf_desc_anti", 0.2, 5.0),
            # 正则化 (alpha/lambda): 对数尺度探索更强正则化。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_anti", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_anti", np.log(1.0), np.log(10)),
            # scale_pos_weight: 严重不平衡 (9.14:1)。强力探索类别加权，范围围绕 9.14。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_anti", 8.0, 12.0),
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            # C: 默认 1.0。非常严重过拟合，上限降低以强力增强正则化。
            "C": hp.loguniform("C_svc_clf_desc_anti", np.log(0.01), np.log(10.0)),
            # gamma: 默认 'scale'。探索对数尺度范围，上限降低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_anti", np.log(1e-6), np.log(0.1)),
            # kernel: 探索不同核
            'kernel': hp.choice('kernel_svc_clf_desc_anti', ['rbf', 'linear', 'poly']),
            # class_weight: 严重不平衡，强制使用 'balanced'。
            'class_weight': hp.choice('cw_svc_clf_desc_anti', ['balanced']),
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_anti', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            # 树数量: 通用范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_anti', 100, 1500, 50),
            # 深度: 默认 6/8。非常严重过拟合，强力控制，上限设为中低。
            'depth': hp.quniform('depth_cat_clf_desc_anti', 3, 10, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_anti', np.log(3.0), np.log(30)),
            # 学习率: 宽泛对数范围
            'learning_rate': hp.loguniform('lr_cat_clf_desc_anti', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_anti', 0, 2.0),
            # auto_class_weights: 严重不平衡，强制使用加权选项。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_anti', ['Balanced', 'SqrtBalanced']),
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            # C: 默认 1.0。非常严重过拟合，上限降低以强力增强正则化。
            "C": hp.loguniform("C_logreg_clf_desc_anti", np.log(0.01), np.log(10.0)),
            # max_iter: 默认 100。必须设置高上限以保证收敛。
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_anti", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_anti', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_anti', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                },
                {
                    'solver': 'liblinear',
                    'penalty_config': hp.choice('penalty_liblinear_desc_anti', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_desc_anti', ['balanced']),
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_anti', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_anti", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_anti", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_anti", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_anti", 4, 10, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_anti", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_anti", 8, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_anti", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_anti', ['balanced']),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_anti", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_anti", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_anti", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_anti", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_anti", np.log(0.005), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_anti", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_anti", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_anti", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_anti", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_anti", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_anti", 8.0, 12.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_anti", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_anti", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_anti", np.log(0.01), np.log(10.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_anti", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_anti', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_anti', ['balanced']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_anti", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_anti", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_anti', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_anti', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_anti', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_anti', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_anti', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_anti', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_anti", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_anti", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_anti", np.log(0.01), np.log(10.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_anti", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_anti', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_anti', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                },
                {
                    'solver': 'liblinear',
                    'penalty_config': hp.choice('penalty_liblinear_morgan_anti', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_anti', ['balanced']),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_anti", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_anti", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_anti", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_anti", 4, 10, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_anti", 10, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_anti", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_anti", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_anti', ['balanced']),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_anti", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_anti", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_anti", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_anti", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_anti", np.log(0.005), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_anti", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_anti", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_anti", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_anti", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_anti", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_anti", 8.0, 12.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_anti", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_anti", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_anti", np.log(0.01), np.log(10.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_anti", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_anti', ['rbf', 'linear', 'poly']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_anti', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_anti', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_anti", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_anti", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_anti', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_anti', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_anti', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_anti', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_anti', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_anti', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_anti", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_anti", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_anti", np.log(0.01), np.log(10.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_anti", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_anti', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_anti', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                },
                {
                    'solver': 'liblinear',
                    'penalty_config': hp.choice('penalty_liblinear_morgan_c_anti', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_anti', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_anti', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_anti", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_anti", 4, 10, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_anti", 10, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_anti", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_maccs_anti", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_maccs_anti', ['balanced']),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_anti", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_anti", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_anti", np.log(0.005), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_anti", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_anti", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_anti", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_anti", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_anti", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_anti", 8.0, 12.0),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_anti", np.log(0.01), np.log(10.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_anti", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_anti', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_anti', ['balanced']),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_anti', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_anti', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_anti', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_anti', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_anti', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_anti', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_anti", np.log(0.01), np.log(10.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_anti", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_anti', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_anti', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                },
                {
                    'solver': 'liblinear',
                    'penalty_config': hp.choice('penalty_liblinear_maccs_anti', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                }   
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_anti', ['balanced']),
        }
    }
}
# ==========================================================================
# 以上是 Antibacterial activity_C_cleaned 数据集的超参数搜索空间定义

# ==========================================================================
# 针对数据集: TBP_R_cleaned(样本数量: 5432, 大型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 大型数据集 -> 采用中等宽松的过拟合控制策略。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_TBP_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_tbp", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_tbp", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_tbp', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_tbp', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_tbp', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_tbp', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_tbp', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (中等宽松过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_tbp", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_tbp", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_tbp", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_tbp", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_desc_tbp", ['sqrt', 'log2', 0.5, 0.7]),
        },

        # --- XGBRegressor 模型参数 (中等宽松过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_tbp", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_tbp", 3, 10, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_tbp", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_tbp", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_tbp", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_tbp", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_tbp", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_tbp", np.log(1.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (中等宽松过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_tbp', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_tbp', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_tbp', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_tbp', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_tbp', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_tbp', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_tbp', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_tbp', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_tbp', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_tbp', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_tbp', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_tbp", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_tbp", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_tbp", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_tbp", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_tbp", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_tbp", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_tbp", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_tbp", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_tbp", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_tbp", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_tbp", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_tbp", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_tbp", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_tbp", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_tbp", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_tbp", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_tbp", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_tbp", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_tbp", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_tbp", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_tbp", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_tbp', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_tbp', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_tbp', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_tbp', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_tbp", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_tbp", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_tbp', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_tbp', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_tbp', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_tbp', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_tbp', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_tbp", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_tbp", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_tbp', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_tbp', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_tbp", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_tbp", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_tbp', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_tbp', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_tbp", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_tbp", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_tbp", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_tbp", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_tbp", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_tbp", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_tbp", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_tbp", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_tbp", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_tbp", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_tbp", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_tbp", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_tbp", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_tbp", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_tbp", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_tbp", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_tbp", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_tbp", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_tbp", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_tbp", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_tbp", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_tbp', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_tbp', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_tbp', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_tbp', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_tbp', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_tbp", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_tbp", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_tbp', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_tbp', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_tbp', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_tbp', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_tbp', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_tbp", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_tbp", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_tbp', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_tbp', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_tbp', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_tbp", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_tbp", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_tbp', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_tbp', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_tbp', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_tbp", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_tbp", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_tbp", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_tbp", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_tbp", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_tbp", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_tbp", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_tbp", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_tbp", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_tbp", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_tbp", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_tbp", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_tbp", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_tbp", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_tbp", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_tbp', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_tbp', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_tbp', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_tbp', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_tbp', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_tbp', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_tbp', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_tbp', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_tbp', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_tbp', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_tbp', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_tbp', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_tbp', ['cd']),
        }
    }
}
# ==========================================================================
# 以上是 TBP_R_cleaned数据集的超参数搜索空间定义

# ==========================================================================
# 针对数据集: Lipophilicity_R_cleaned(样本数量: 4200, 大型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 大型数据集 -> 采用中等宽松的过拟合控制策略。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_Lipophilicity_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_lipo", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_lipo", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_lipo', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_lipo', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_lipo', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_lipo', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_lipo', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (中等宽松过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_lipo", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_lipo", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_lipo", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_lipo", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_desc_lipo", ['sqrt', 'log2', 0.5, 0.7]),
        },

        # --- XGBRegressor 模型参数 (中等宽松过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_lipo", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_lipo", 3, 10, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_lipo", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_lipo", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_lipo", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_lipo", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_lipo", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_lipo", np.log(1.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (中等宽松过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_lipo', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_lipo', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_lipo', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_lipo', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_lipo', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_lipo', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_lipo', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_lipo', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_lipo', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_lipo', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_lipo', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_lipo", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_lipo", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_lipo", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_lipo", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_lipo", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_lipo", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_lipo", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_lipo", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_lipo", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_lipo", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_lipo", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_lipo", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_lipo", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_lipo", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_lipo", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_lipo", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_lipo", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_lipo", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_lipo", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_lipo", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_lipo", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_lipo', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_lipo', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_lipo', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_lipo', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_lipo", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_lipo", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_lipo', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_lipo', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_lipo', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_lipo', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_lipo', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_lipo", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_lipo", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_lipo', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_lipo', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_lipo", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_lipo", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_lipo', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_lipo', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_lipo", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_lipo", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_lipo", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_lipo", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_lipo", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_lipo", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_lipo", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_lipo", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_lipo", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_lipo", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_lipo", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_lipo", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_lipo", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_lipo", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_lipo", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_lipo", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_lipo", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_lipo", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_lipo", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_lipo", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_lipo", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_lipo', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_lipo', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_lipo', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_lipo', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_lipo', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_lipo", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_lipo", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_lipo', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_lipo', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_lipo', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_lipo', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_lipo', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_lipo", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_lipo", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_lipo', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_lipo', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_lipo', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_lipo", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_lipo", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_lipo', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_lipo', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_lipo', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_lipo", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_lipo", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_lipo", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_lipo", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_lipo", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_lipo", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_lipo", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_lipo", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_lipo", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_lipo", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_lipo", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_lipo", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_lipo", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_lipo", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_lipo", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_lipo', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_lipo', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_lipo', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_lipo', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_lipo', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_lipo', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_lipo', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_lipo', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_lipo', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_lipo', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_lipo', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_lipo', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_lipo', ['cd']),
        }
    }
} 
# ==========================================================================
# 以上是 Lipophilicity_R_cleaned数据集的超参数搜索空间定义

# ==========================================================================
# 针对数据集: KH_R_cleaned(样本数量: 3644, 大型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 大型数据集 -> 采用中等宽松的过拟合控制策略。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_KH_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_kh", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_kh", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_kh', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_kh', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_kh', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_kh', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_kh', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (中等宽松过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_kh", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_kh", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_kh", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_kh", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_desc_kh", ['sqrt', 'log2', 0.5, 0.7]),
        },

        # --- XGBRegressor 模型参数 (中等宽松过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_kh", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_kh", 3, 10, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_kh", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_kh", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_kh", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_kh", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_kh", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_kh", np.log(1.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (中等宽松过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_kh', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_kh', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_kh', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_kh', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_kh', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_kh', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_kh', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_kh', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_kh', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_kh', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_kh', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_kh", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_kh", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_kh", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_kh", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_kh", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_kh", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_kh", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_kh", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_kh", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_kh", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_kh", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_kh", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_kh", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_kh", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_kh", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_kh", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_kh", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_kh", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_kh", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_kh", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_kh", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_kh', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_kh', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_kh', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_kh', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_kh", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_kh", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_kh', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_kh', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_kh', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_kh', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_kh', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_kh", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_kh", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_kh', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_kh', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_kh", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_kh", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_kh', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_kh', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_kh", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_kh", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_kh", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_kh", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_kh", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_kh", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_kh", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_kh", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_kh", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_kh", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_kh", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_kh", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_kh", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_kh", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_kh", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_kh", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_kh", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_kh", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_kh", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_kh", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_kh", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_kh', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_kh', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_kh', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_kh', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_kh', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_kh", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_kh", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_kh', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_kh', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_kh', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_kh', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_kh', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_kh", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_kh", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_kh', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_kh', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_kh', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_kh", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_kh", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_kh', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_kh', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_kh', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_kh", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_kh", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_kh", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_kh", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_kh", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_kh", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_kh", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_kh", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_kh", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_kh", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_kh", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_kh", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_kh", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_kh", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_kh", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_kh', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_kh', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_kh', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_kh', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_kh', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_kh', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_kh', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_kh', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_kh', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_kh', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_kh', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_kh', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_kh', ['cd']),
        }
    }
}  
# ==========================================================================
# 以上是 KH_R_cleaned数据集的超参数搜索空间定义
# ==========================================================================
# 针对数据集: pka_acidic_R_cleaned(样本数量: 3260, 大型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 大型数据集 -> 采用中等宽松的过拟合控制策略。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_pKa_acidic_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_pka", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_pka", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_pka', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_pka', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_pka', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_pka', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_pka', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (中等宽松过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_pka", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_pka", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_pka", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_pka", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_desc_pka", ['sqrt', 'log2', 0.5, 0.7]),
        },

        # --- XGBRegressor 模型参数 (中等宽松过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_pka", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_pka", 3, 10, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_pka", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_pka", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_pka", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_pka", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_pka", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_pka", np.log(1.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (中等宽松过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_pka', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_pka', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_pka', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_pka', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_pka', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_pka', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_pka', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_pka', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_pka', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_pka', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_pka', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_pka", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_pka", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_pka", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_pka", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_pka", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_pka", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_pka", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_pka", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_pka", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_pka", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_pka", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_pka", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_pka", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_pka", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_pka", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_pka", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_pka", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_pka", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_pka", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_pka", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_pka", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_pka', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_pka', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_pka', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_pka', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_pka", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_pka", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_pka', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_pka', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_pka', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_pka', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_pka', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_pka", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_pka", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_pka', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_pka', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_pka", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_pka", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_pka', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_pka', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_pka", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_pka", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_pka", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_pka", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_pka", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_pka", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_pka", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_pka", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_pka", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_pka", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_pka", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_pka", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_pka", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_pka", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_pka", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_pka", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_pka", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_pka", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_pka", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_pka", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_pka", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_pka', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_pka', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_pka', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_pka', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_pka', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_pka", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_pka", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_pka', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_pka', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_pka', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_pka', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_pka', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_pka", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_pka", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_pka', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_pka', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_pka', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_pka", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_pka", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_pka', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_pka', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_pka', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_pka", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_pka", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_pka", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_pka", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_pka", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_pka", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_pka", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_pka", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_pka", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_pka", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_pka", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_pka", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_pka", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_pka", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_pka", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_pka', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_pka', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_pka', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_pka', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_pka', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_pka', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_pka', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_pka', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_pka', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_pka', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_pka', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_pka', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_pka', ['cd']),
        }
    }
}
# ==========================================================================
# 以上是 pKa_acidic_R_cleaned数据集的超参数搜索空间定义
# ==========================================================================
# 针对数据集: PLV_R_cleaned(样本数量: 2817, 大型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 大型数据集 -> 采用中等宽松的过拟合控制策略。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_PLV_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_plv", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_plv", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_plv', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_plv', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_plv', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_plv', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_plv', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (中等宽松过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_plv", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_plv", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_plv", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_plv", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_desc_plv", ['sqrt', 'log2', 0.5, 0.7]),
        },

        # --- XGBRegressor 模型参数 (中等宽松过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_plv", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_plv", 3, 10, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_plv", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_plv", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_plv", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_plv", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_plv", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_plv", np.log(1.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (中等宽松过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_plv', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_plv', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_plv', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_plv', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_plv', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_plv', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_plv', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_plv', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_plv', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_plv', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_plv', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_plv", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_plv", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_plv", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_plv", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_plv", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_plv", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_plv", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_plv", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_plv", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_plv", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_plv", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_plv", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_plv", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_plv", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_plv", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_plv", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_plv", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_plv", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_plv", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_plv", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_plv", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_plv', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_plv', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_plv', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_plv', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_plv", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_plv", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_plv', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_plv', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_plv', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_plv', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_plv', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_plv", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_plv", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_plv', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_plv', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_plv", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_plv", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_plv', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_plv', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_plv", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_plv", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_plv", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_plv", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_plv", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_plv", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_plv", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_plv", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_plv", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_plv", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_plv", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_plv", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_plv", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_plv", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_plv", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_plv", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_plv", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_plv", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_plv", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_plv", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_plv", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_plv', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_plv', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_plv', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_plv', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_plv', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_plv", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_plv", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_plv', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_plv', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_plv', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_plv', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_plv', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_plv", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_plv", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_plv', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_plv', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_plv', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_plv", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_plv", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_plv', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_plv', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_plv', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_plv", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_plv", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_plv", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_plv", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_plv", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_plv", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_plv", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_plv", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_plv", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_plv", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_plv", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_plv", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_plv", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_plv", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_plv", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_plv', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_plv', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_plv', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_plv', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_plv', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_plv', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_plv', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_plv', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_plv', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_plv', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_plv', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_plv', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_plv', ['cd']),
        }
    }
}
# ==========================================================================
# 以上是 PLV_R_cleaned数据集的超参数搜索空间定义
# ==========================================================================
# 针对数据集: KOA_R_cleaned(样本数量: 2196, 大型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 大型数据集 -> 采用中等宽松的过拟合控制策略。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_KOA_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_koa", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_koa", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_koa', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_koa', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_koa', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_koa', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_koa', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (中等宽松过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_koa", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_koa", 5, 16, 1), # 上限放宽
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_koa", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_koa", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_desc_koa", ['sqrt', 'log2', 0.5, 0.7]),
        },

        # --- XGBRegressor 模型参数 (中等宽松过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_koa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_koa", 3, 10, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_koa", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_koa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_koa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_koa", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_koa", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_koa", np.log(1.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (中等宽松过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_koa', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_koa', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_koa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_koa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_koa', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_koa', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_koa', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_koa', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_koa', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_koa', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_koa', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_koa", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_koa", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_koa", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_koa", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_koa", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_koa", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_koa", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_koa", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_koa", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_koa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_koa", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_koa", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_koa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_koa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_koa", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_koa", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_koa", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_koa", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_koa", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_koa", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_koa", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_koa', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_koa', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_koa', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_koa', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_koa", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_koa", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_koa', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_koa', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_koa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_koa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_koa', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_koa", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_koa", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_koa', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_koa', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_koa", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_koa", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_koa', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_koa', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_koa", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_koa", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_koa", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_koa", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_koa", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_koa", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_koa", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_koa", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_koa", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_koa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_koa", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_koa", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_koa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_koa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_koa", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_koa", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_koa", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_koa", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_koa", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_koa", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_koa", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_koa', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_koa', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_koa', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_koa', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_koa', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_koa", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_koa", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_koa', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_koa', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_koa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_koa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_koa', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_koa", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_koa", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_koa', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_koa', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_koa', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_koa", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_koa", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_koa', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_koa', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_koa', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_koa", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_koa", 5, 16, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_koa", 5, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_koa", 3, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_koa", ['sqrt', 'log2', 0.5, 0.7]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_koa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_koa", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_koa", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_koa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_koa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_koa", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_koa", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_koa", np.log(1.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_koa", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_koa", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_koa', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_koa', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_koa', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_koa', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_koa', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_koa', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_koa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_koa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_koa', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_koa', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_koa', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_koa', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_koa', ['cd']),
        }
    }
}
# ==========================================================================
# 以上是 KOA_R_cleaned数据集的超参数搜索空间定义
# ==========================================================================
# 针对数据集: esol_R_cleaned(样本数量: 1123, 中型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 中型数据集 -> 采用中等严格的过拟合控制策略。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_esol_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_esol", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_esol", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_esol', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_esol', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_esol', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_esol', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_esol', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (中等严格过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_esol", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_esol", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_esol", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_esol", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_reg_desc_esol", ['sqrt', 'log2', 0.4, 0.6]),
        },

        # --- XGBRegressor 模型参数 (中等严格过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_esol", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_esol", 3, 7, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_esol", np.log(0.005), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_esol", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_esol", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_esol", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_esol", np.log(0.05), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_esol", np.log(1.5), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (中等严格过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_esol', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_desc_esol', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_esol', np.log(3.0), np.log(40)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_esol', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_esol', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_esol', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_esol', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_esol', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_esol', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_esol', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_esol', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_esol", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_esol", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_esol", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_esol", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_esol", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_esol", 8, 35, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_esol", ['sqrt', 'log2', 0.2, 0.4]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_esol", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_esol", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_esol", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_esol", 3, 7, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_esol", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_esol", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_esol", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_esol", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_esol", np.log(0.05), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_esol", np.log(1.5), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_esol", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_esol", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_esol", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_esol", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_esol', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_esol', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_esol', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_esol', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_esol", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_esol", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_esol', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_esol', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_esol', np.log(3.0), np.log(40)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_esol', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_esol', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_esol", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_esol", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_esol', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_esol', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_esol", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_esol", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_esol', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_esol', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_esol", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_esol", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_esol", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_esol", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_esol", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_esol", 8, 35, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_esol", ['sqrt', 'log2', 0.4, 0.6]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_esol", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_esol", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_esol", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_esol", 3, 7, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_esol", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_esol", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_esol", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_esol", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_esol", np.log(0.05), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_esol", np.log(1.5), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_esol", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_esol", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_esol", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_esol", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_esol', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_esol', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_esol', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_esol', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_esol', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_esol", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_esol", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_esol', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_esol', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_esol', np.log(3.0), np.log(40)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_esol', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_esol', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_esol", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_esol", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_esol', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_esol', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_esol', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_esol", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_esol", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_esol', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_esol', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_esol', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_esol", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_esol", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_esol", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_esol", 8, 35, 2),
            "max_features": hp.choice("max_features_rf_reg_maccs_esol", ['sqrt', 'log2', 0.4, 0.6]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_esol", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_esol", 3, 7, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_esol", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_esol", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_esol", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_esol", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_esol", np.log(0.05), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_esol", np.log(1.5), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_esol", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_esol", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_esol', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_esol', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_esol', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_esol', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_esol', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_esol', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_esol', np.log(3.0), np.log(40)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_esol', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_esol', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_esol', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_esol', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_esol', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_esol', ['cd']),
        }
    }
}
# ==========================================================================
# 以上是 esol_R_cleaned数据集的超参数搜索空间定义

# ==========================================================================
# 针对数据集: FBA_R_cleaned(样本数量: 734, 小型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 小型数据集 -> 采用最严格的过拟合控制策略。大幅降低树深度、提高叶节点样本数；增强正则化。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_FBA_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_fba", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_fba", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_fba', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_fba', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_fba', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_fba', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_fba', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (最严格过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_fba", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_fba", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_fba", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_fba", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_desc_fba", ['sqrt', 'log2', 0.3, 0.5]),
        },

        # --- XGBRegressor 模型参数 (最严格过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_fba", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_fba", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_fba", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_fba", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_fba", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_fba", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_fba", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_fba", np.log(2.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (最严格过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_fba', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_fba', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_fba', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_fba', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_fba', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_fba', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_fba', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_fba', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_fba', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_fba', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_fba', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_fba", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_fba", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_fba", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_fba", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_fba", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_fba", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_fba", ['sqrt', 'log2', 0.2, 0.3]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_fba", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_fba", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_fba", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_fba", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_fba", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_fba", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_fba", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_fba", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_fba", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_fba", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_fba", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_fba", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_fba", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_fba", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_fba', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_fba', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_fba', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_fba', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_fba", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_fba", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_fba', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_fba', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_fba', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_fba', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_fba', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_fba", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_fba", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_fba', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_fba', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_fba", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_fba", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_fba', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_fba', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_fba", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_fba", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_fba", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_fba", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_fba", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_fba", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_fba", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_fba", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_fba", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_fba", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_fba", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_fba", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_fba", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_fba", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_fba", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_fba", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_fba", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_fba", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_fba", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_fba", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_fba", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_fba', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_fba', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_fba', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_fba', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_fba', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_fba", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_fba", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_fba', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_fba', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_fba', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_fba', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_fba', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_fba", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_fba", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_fba', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_fba', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_fba', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_fba", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_fba", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_fba', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_fba', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_fba', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_fba", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_fba", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_fba", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_fba", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_maccs_fba", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_fba", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_fba", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_fba", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_fba", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_fba", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_fba", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_fba", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_fba", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_fba", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_fba", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_fba', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_fba', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_fba', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_fba', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_fba', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_fba', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_fba', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_fba', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_fba', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_fba', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_fba', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_fba', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_fba', ['cd']),
        }
    }
}
# ==========================================================================
# 以上是 FBA_R_cleaned数据集的超参数搜索空间定义

# ==========================================================================
# 针对数据集: KOC-2_R_cleaned(样本数量: 728, 小型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 小型数据集 -> 采用最严格的过拟合控制策略。大幅降低树深度、提高叶节点样本数；增强正则化。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_KOC_2_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_koc2", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_koc2", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_koc2', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_koc2', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_koc2', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_koc2', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_koc2', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (最严格过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_koc2", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_koc2", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_koc2", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_koc2", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_desc_koc2", ['sqrt', 'log2', 0.3, 0.5]),
        },

        # --- XGBRegressor 模型参数 (最严格过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_koc2", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_koc2", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_koc2", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_koc2", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_koc2", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_koc2", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_koc2", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_koc2", np.log(2.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (最严格过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_koc2', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_koc2', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_koc2', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_koc2', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_koc2', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_koc2', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_koc2', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_koc2', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_koc2', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_koc2', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_koc2', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_koc2", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_koc2", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_koc2", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_koc2", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_koc2", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_koc2", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_koc2", ['sqrt', 'log2', 0.2, 0.3]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_koc2", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_koc2", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_koc2", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_koc2", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_koc2", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_koc2", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_koc2", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_koc2", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_koc2", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_koc2", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_koc2", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_koc2", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_koc2", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_koc2", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_koc2', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_koc2', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_koc2', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_koc2', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_koc2", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_koc2", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_koc2', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_koc2', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_koc2', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_koc2', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_koc2', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_koc2", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_koc2", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_koc2', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_koc2', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_koc2", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_koc2", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_koc2', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_koc2', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_koc2", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_koc2", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_koc2", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_koc2", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_koc2", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_koc2", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_koc2", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_koc2", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_koc2", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_koc2", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_koc2", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_koc2", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_koc2", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_koc2", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_koc2", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_koc2", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_koc2", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_koc2", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_koc2", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_koc2", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_koc2", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_koc2', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_koc2', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_koc2', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_koc2', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_koc2', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_koc2", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_koc2", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_koc2', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_koc2', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_koc2', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_koc2', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_koc2', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_koc2", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_koc2", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_koc2', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_koc2', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_koc2', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_koc2", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_koc2", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_koc2', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_koc2', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_koc2', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_koc2", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_koc2", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_koc2", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_koc2", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_maccs_koc2", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_koc2", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_koc2", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_koc2", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_koc2", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_koc2", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_koc2", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_koc2", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_koc2", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_koc2", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_koc2", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_koc2', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_koc2', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_koc2', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_koc2', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_koc2', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_koc2', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_koc2', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_koc2', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_koc2', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_koc2', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_koc2', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_koc2', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_koc2', ['cd']),
        }
    }
}  
# ==========================================================================
# 以上是 KOC-2_R_cleaned数据集的超参数搜索空间定义

# ==========================================================================
# 针对数据集: FBC_R_cleaned(样本数量: 692, 小型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso/Ridge 严重欠拟合/表现差。
# 策略: 小型数据集 -> 采用最严格的过拟合控制策略。大幅降低树深度、提高叶节点样本数；增强正则化。
#       针对 Lasso/Ridge，大幅放宽 alpha 搜索范围。
# ==========================================================================

HYPER_PARAMS_FBC_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_fbc", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_fbc", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_fbc', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_fbc', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_fbc', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_fbc', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_fbc', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (最严格过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_fbc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_fbc", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_fbc", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_fbc", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_desc_fbc", ['sqrt', 'log2', 0.3, 0.5]),
        },

        # --- XGBRegressor 模型参数 (最严格过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_fbc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_fbc", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_fbc", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_fbc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_fbc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_fbc", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_fbc", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_fbc", np.log(2.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (最严格过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_fbc', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_fbc', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_fbc', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_fbc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_fbc', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_fbc', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_fbc', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_fbc', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_fbc', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_fbc', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_fbc', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_fbc", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_fbc", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_fbc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_fbc", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_fbc", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_fbc", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_fbc", ['sqrt', 'log2', 0.2, 0.3]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_fbc", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_fbc", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_fbc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_fbc", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_fbc", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_fbc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_fbc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_fbc", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_fbc", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_fbc", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_fbc", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_fbc", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_fbc", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_fbc", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_fbc', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_fbc', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_fbc', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_fbc', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_fbc", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_fbc", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_fbc', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_fbc', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_fbc', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_fbc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_fbc', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_fbc", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_fbc", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_fbc', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_fbc', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_fbc", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_fbc", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_fbc', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_fbc', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_fbc", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_fbc", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_fbc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_fbc", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_fbc", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_fbc", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_fbc", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_fbc", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_fbc", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_fbc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_fbc", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_fbc", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_fbc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_fbc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_fbc", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_fbc", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_fbc", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_fbc", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_fbc", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_fbc", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_fbc", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_fbc', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_fbc', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_fbc', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_fbc', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_fbc', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_fbc", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_fbc", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_fbc', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_fbc', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_fbc', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_fbc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_fbc', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_fbc", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_fbc", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_fbc', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_fbc', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_fbc', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_fbc", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_fbc", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_fbc', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_fbc', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_fbc', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_fbc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_fbc", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_fbc", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_fbc", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_maccs_fbc", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_fbc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_fbc", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_fbc", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_fbc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_fbc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_fbc", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_fbc", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_fbc", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_fbc", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_fbc", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_fbc', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_fbc', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_fbc', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_fbc', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_fbc', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_fbc', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_fbc', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_fbc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_fbc', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_fbc', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_fbc', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_fbc', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_fbc', ['cd']),
        }
    }
} 
# ==========================================================================
# 以上是 FBC_R_cleaned数据集的超参数搜索空间定义

# ==========================================================================
# 针对数据集: freesolv_R_cleaned(样本数量: 642, 小型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso 严重欠拟合。
# 策略: 小型数据集 -> 采用最严格的过拟合控制策略。大幅降低树深度、提高叶节点样本数；增强正则化。
#       针对 Lasso，大幅放宽 alpha 搜索范围至更小的值。
# ==========================================================================

HYPER_PARAMS_freesolv_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_free", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_free", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_free', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_free', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_free', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_free', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_free', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (最严格过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_free", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_free", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_free", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_free", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_desc_free", ['sqrt', 'log2', 0.3, 0.5]),
        },

        # --- XGBRegressor 模型参数 (最严格过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_free", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_free", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_free", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_free", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_free", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_free", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_free", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_free", np.log(2.0), np.log(10)),
        },

        # --- CatBoostRegressor 模型参数 (最严格过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_free', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_free', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_free', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_desc_free', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_free', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_free', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_free', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_free', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_free', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_desc_free', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_free', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_free", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_free", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_free", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_free", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_free", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_free", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_free", ['sqrt', 'log2', 0.2, 0.3]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_free", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_free", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_free", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_free", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_free", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_free", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_free", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_free", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_free", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_free", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_free", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_free", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_free", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_free", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_free', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_free', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_free', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_free', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_free", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_free", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_free', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_free', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_free', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_free', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_free', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_free", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_free", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_free', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_free', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_free", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_free", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_free', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_free', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_free", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_free", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_free", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_free", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_free", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_free", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_free", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_free", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_free", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_free", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_free", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_free", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_free", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_free", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_free", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_free", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_free", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_free", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_free", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_free", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_free", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_free', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_free', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_free', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_free', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_free', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_free", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_free", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_free', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_free', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_free', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_free', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_free', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_free", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_free", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_free', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_free', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_free', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_free", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_free", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_free', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_free', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_free', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_free", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_free", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_free", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_free", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_maccs_free", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_free", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_free", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_free", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_free", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_free", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_free", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_free", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_free", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_free", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_free", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_free', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_free', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_free', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_free', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_free', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_free', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_free', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_free', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_free', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_free', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_free', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_free', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_free', ['cd']),
        }
    }
}
# ==========================================================================
# 以上是 freesolv_R_cleaned数据集的超参数搜索空间定义

# ==========================================================================
# 针对数据集: tfishbio_R_cleaned(样本数量: 541, 小型)
# 任务类型: 回归
# 基线分析: 普遍严重过拟合 (train_r2 >> test_r2)，Lasso 严重欠拟合。
# 策略: 小型数据集 -> 采用最严格的过拟合控制策略。大幅降低树深度、提高叶节点样本数；增强正则化。
#       针对 Lasso，大幅放宽 alpha 搜索范围至更小的值。
# ==========================================================================

HYPER_PARAMS_tfishbio_R_cleaned= {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_tfish", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_desc_tfish", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_desc_tfish', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_tfish', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_desc_tfish', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_desc_tfish', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_desc_tfish', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- RandomForestRegressor 模型参数 (最严格过拟合控制) ---
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_tfish", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_desc_tfish", 3, 8, 1), # 上限非常低
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_tfish", 15, 60, 2), # 下限非常高
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_tfish", 10, 40, 2), # 下限非常高
            "max_features": hp.choice("max_features_rf_reg_desc_tfish", ['sqrt', 'log2', 0.3, 0.5]),
        },

        # --- XGBRegressor 模型参数 (最严格过拟合控制) ---
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_tfish", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_tfish", 2, 5, 1), # 上限非常低
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_tfish", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_desc_tfish", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_tfish", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_desc_tfish", 0.5, 5.0), # 下限高
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_tfish", np.log(0.1), np.log(10)), # 下限高
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_tfish", np.log(2.0), np.log(10)), # 下限高
        },

        # --- CatBoostRegressor 模型参数 (最严格过拟合控制) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_tfish', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_desc_tfish', 3, 6, 1), # 上限非常低
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_tfish', np.log(5.0), np.log(50)), # 下限非常高
            'learning_rate': hp.loguniform('lr_cat_reg_desc_tfish', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_tfish', 0, 2.0),
        },

        # --- Ridge 模型参数 ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_tfish', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_desc_tfish', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_desc_tfish', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (修正欠拟合) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_tfish', np.log(1e-5), np.log(1.0)), # 大幅降低 alpha 范围
            'solver': hp.choice('solver_lasso_reg_desc_tfish', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_desc_tfish', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_tfish", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_tfish", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_tfish", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_tfish", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_tfish", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_tfish", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_tfish", ['sqrt', 'log2', 0.2, 0.3]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_tfish", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_tfish", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_tfish", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_tfish", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_tfish", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_tfish", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_tfish", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_tfish", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_tfish", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_tfish", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_tfish", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_tfish", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_tfish", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_tfish", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_tfish', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_tfish', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_tfish', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_tfish', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_tfish", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_tfish", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_tfish', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_tfish', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_tfish', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_tfish', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_tfish', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_tfish", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_tfish", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_tfish', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_tfish', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_tfish", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_tfish", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_tfish', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_tfish', ['cd']),
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_c_tfish", 1, 5, 1),
            "length": hp.quniform("length_rf_reg_morgan_c_tfish", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_tfish", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_tfish", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_tfish", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_tfish", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_tfish", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_c_tfish", 1, 5, 1),
            "length": hp.quniform("length_xgb_reg_morgan_c_tfish", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_tfish", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_tfish", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_tfish", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_tfish", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_tfish", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_tfish", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_tfish", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_tfish", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "radius": hp.quniform("radius_svr_reg_morgan_c_tfish", 1, 5, 1),
            "length": hp.quniform("length_svr_reg_morgan_c_tfish", 100, 5000, 100),
            "C": hp.loguniform("C_svr_reg_morgan_c_tfish", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_tfish", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_tfish', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_tfish', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_tfish', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_tfish', -1.0, 1.0),
            'scaler': hp.choice('scaler_svr_reg_morgan_c_tfish', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "CatBoostRegressor": {
            "radius": hp.quniform("radius_cat_reg_morgan_c_tfish", 1, 5, 1),
            "length": hp.quniform("length_cat_reg_morgan_c_tfish", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_reg_morgan_c_tfish', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_tfish', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_tfish', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_tfish', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_tfish', 0, 2.0),
        },
        "Ridge": {
            "radius": hp.quniform("radius_ridge_reg_morgan_c_tfish", 1, 5, 1),
            "length": hp.quniform("length_ridge_reg_morgan_c_tfish", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_tfish', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_morgan_c_tfish', ['svd', 'lsqr', 'sparse_cg']),
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_tfish', ['standard', 'minmax', 'maxabs', 'robust'])
        },
        "Lasso": {
            "radius": hp.quniform("radius_lasso_reg_morgan_c_tfish", 1, 5, 1),
            "length": hp.quniform("length_lasso_reg_morgan_c_tfish", 100, 5000, 100),
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_tfish', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_tfish', ['cd']),
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_tfish', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_tfish", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_tfish", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_tfish", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_tfish", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_reg_maccs_tfish", ['sqrt', 'log2', 0.3, 0.5]),
        },
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_tfish", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_tfish", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_tfish", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_tfish", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_tfish", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_tfish", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_tfish", np.log(0.1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_tfish", np.log(2.0), np.log(10)),
        },
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_tfish", np.log(0.01), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_tfish", np.log(1e-5), np.log(0.1)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_tfish', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_tfish', ['rbf', 'linear', 'poly']),
            'degree': hp.quniform('degree_svr_reg_maccs_tfish', 2, 4, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_tfish', -1.0, 1.0),
        },
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_tfish', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_tfish', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_tfish', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_tfish', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_tfish', 0, 2.0),
        },
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_tfish', np.log(1e-4), np.log(1000)),
            'solver': hp.choice('solver_ridge_reg_maccs_tfish', ['svd', 'lsqr', 'sparse_cg']),
        },
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_tfish', np.log(1e-5), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_tfish', ['cd']),
        }
    }
}
# ==========================================================================
# 以上是 tfishbio_R_cleaned数据集的超参数搜索空间定义

# N-t-dataset

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: ames_mutagenicity_C_cleaned
# 样本数量: 9340 (大型)
# 类别不平衡比例: 类别平衡
# 基线表现: 普遍存在严重过拟合，但整体性能潜力良好。
#
# 策略: 大型数据集+严重过拟合 -> 强力控制过拟合 + 探索性类别加权
# ==========================================================================

HYPER_PARAMS_ames_mutagenicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_desc_ames", 100, 1500, 50),
            # 深度: 强力控制，上限设为中等
            "max_depth": hp.quniform("max_depth_rf_clf_desc_ames", 5, 14, 1),
            # 分裂/叶节点样本数: 提高下限以抑制过拟合
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_ames", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_ames", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_desc_ames", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_desc_ames', ['balanced', None]),
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_ames", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_ames", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_ames", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_ames", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_ames", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_desc_ames", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_ames", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_ames", np.log(1.0), np.log(10)),
            # scale_pos_weight: 类别平衡，围绕 1.0 小范围探索
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_ames", 0.8, 1.2),
        },

        # --- SVC 模型参数 (基线过拟合较轻) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_desc_ames", np.log(0.01), np.log(10.0)), # 允许更广的探索
            "gamma": hp.loguniform("gamma_svc_clf_desc_ames", np.log(1e-5), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_desc_ames', ['rbf', 'linear', 'poly']),
            'class_weight': hp.choice('cw_svc_clf_desc_ames', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_desc_ames', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_ames', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_desc_ames', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_ames', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_ames', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_ames', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_ames', ['Balanced', 'SqrtBalanced', None]),
        },

        # --- LogisticRegression 模型参数 (基线过拟合较轻) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_ames", np.log(0.01), np.log(10.0)), # 允许更广的探索
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_ames", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_ames', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_ames', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_ames', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_desc_ames', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
        # ... (结构与 Molecular_Descriptors 类似，但正则化参数可能需要更严格)
        "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_ames", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_ames", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_ames", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_ames", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_ames", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_ames", 5, 30, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_ames", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_ames', ['balanced', None]),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_ames", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_ames", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_ames", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_ames", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_ames", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_ames", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_ames", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_ames", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_ames", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_ames", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_ames", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_ames", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_ames", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_ames", np.log(0.01), np.log(10.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_ames", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_ames', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_ames', ['balanced', None]),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_ames", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_ames", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_ames', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_ames', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_ames', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_ames', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_ames', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_ames', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_ames", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_ames", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_ames", np.log(0.01), np.log(10.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_ames", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_ames', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_ames', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_ames', ['balanced', None]),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
        # ... (与 Morgan Binary 类似, 但 SVC 和 LogReg 需要 scaler)
        "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_ames", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_ames", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_ames", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_ames", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_ames", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_ames", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_ames", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_ames', ['balanced', None]),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_ames", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_ames", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_ames", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_ames", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_ames", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_ames", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_ames", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_ames", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_ames", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_ames", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_ames", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_ames", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_ames", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_ames", np.log(0.01), np.log(10.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_ames", np.log(1e-5), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_ames', ['rbf', 'linear', 'poly']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_ames', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_ames', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_ames", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_ames", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_ames', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_ames', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_ames', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_ames', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_ames', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_ames', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_ames", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_ames", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_ames", np.log(0.01), np.log(10.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_ames", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_ames', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_ames', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_ames', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_ames', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # ... (与 Molecular_Descriptors 类似)
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_ames", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_ames", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_ames", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_ames", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_ames", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_maccs_ames', ['balanced', None]),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_ames", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_ames", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_ames", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_ames", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_ames", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_ames", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_ames", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_ames", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_ames", 0.8, 1.2),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_ames", np.log(0.01), np.log(10.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_ames", np.log(1e-5), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_maccs_ames', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_ames', ['balanced', None]),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_ames', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_ames', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_ames', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_ames', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_ames', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_ames', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_ames", np.log(0.01), np.log(10.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_ames", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_ames', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_ames', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_ames', ['balanced', None]),
        }
    }
}
# ==========================================================================
# 以上是 ames_mutagenicity_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: ocular_toxicity_C_cleaned
# 样本数量: 5112 (大型)
# 类别不平衡比例: 严重不平衡
# 基线表现: 非常严重的过拟合，少数类召回率极低。
#
# 策略: 大型数据集+严重过拟合+严重不平衡 -> 强力控制过拟合 + 强制类别加权
# ==========================================================================

HYPER_PARAMS_ocular_toxicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_desc_ocular", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_desc_ocular", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_ocular", 10, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_ocular", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_desc_ocular", ['sqrt', 'log2', 0.5]),
            # class_weight: 严重不平衡，强制使用 'balanced'
            'class_weight': hp.choice('cw_rf_clf_desc_ocular', ['balanced']),
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_ocular", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_ocular", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_ocular", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_ocular", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_ocular", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_desc_ocular", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_ocular", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_ocular", np.log(1.0), np.log(15)),
            # scale_pos_weight: 严重不平衡，探索较宽的加权范围
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_ocular", 2.0, 10.0),
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_desc_ocular", np.log(0.01), np.log(5.0)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_ocular", np.log(1e-5), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_desc_ocular', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_desc_ocular', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_desc_ocular', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_ocular', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_desc_ocular', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_ocular', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_ocular', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_ocular', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_ocular', ['Balanced', 'SqrtBalanced']),
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_ocular", np.log(0.01), np.log(5.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_ocular", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_ocular', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_ocular', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_ocular', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_desc_ocular', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_ocular", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_ocular", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_ocular", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_ocular", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_ocular", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_ocular", 8, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_ocular", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_ocular', ['balanced']),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_ocular", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_ocular", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_ocular", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_ocular", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_ocular", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_ocular", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_ocular", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_ocular", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_ocular", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_ocular", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_ocular", 2.0, 10.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_ocular", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_ocular", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_ocular", np.log(0.01), np.log(5.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_ocular", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_ocular', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_ocular', ['balanced']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_ocular", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_ocular", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_ocular', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_ocular', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_ocular', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_ocular', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_ocular', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_ocular', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_ocular", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_ocular", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_ocular", np.log(0.01), np.log(5.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_ocular", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_ocular', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_ocular', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_ocular', ['balanced']),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_ocular", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_ocular", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_ocular", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_ocular", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_ocular", 10, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_ocular", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_ocular", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_ocular', ['balanced']),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_ocular", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_ocular", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_ocular", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_ocular", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_ocular", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_ocular", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_ocular", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_ocular", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_ocular", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_ocular", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_ocular", 2.0, 10.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_ocular", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_ocular", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_ocular", np.log(0.01), np.log(5.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_ocular", np.log(1e-5), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_ocular', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_ocular', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_ocular', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_ocular", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_ocular", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_ocular', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_ocular', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_ocular', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_ocular', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_ocular', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_ocular', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_ocular", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_ocular", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_ocular", np.log(0.01), np.log(5.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_ocular", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_ocular', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_ocular', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_ocular', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_ocular', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_ocular", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_ocular", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_ocular", 10, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_ocular", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_maccs_ocular", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_maccs_ocular', ['balanced']),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_ocular", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_ocular", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_ocular", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_ocular", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_ocular", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_ocular", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_ocular", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_ocular", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_ocular", 2.0, 10.0),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_ocular", np.log(0.01), np.log(5.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_ocular", np.log(1e-5), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_ocular', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_ocular', ['balanced']),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_ocular', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_ocular', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_ocular', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_ocular', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_ocular', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_ocular', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_ocular", np.log(0.01), np.log(5.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_ocular", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_ocular', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_ocular', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_ocular', ['balanced']),
        }
    }
}
# ==========================================================================
# 以上是 ocular_toxicity_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: Androgen_Receptor_C_cleaned
# 样本数量: 2769 (大型)
# 类别不平衡比例: 类别平衡
# 基线表现: 非常严重的过拟合，但整体性能潜力良好。
#
# 策略: 大型数据集+严重过拟合 -> 强力控制过拟合 + 探索性类别加权
# ==========================================================================

HYPER_PARAMS_Androgen_Receptor_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_desc_andro", 100, 1500, 50),
            # 深度: 强力控制，上限设为中等
            "max_depth": hp.quniform("max_depth_rf_clf_desc_andro", 5, 14, 1),
            # 分裂/叶节点样本数: 提高下限
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_andro", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_andro", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_desc_andro", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_desc_andro', ['balanced', None]),
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_andro", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_andro", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_andro", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_andro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_andro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_desc_andro", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_andro", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_andro", np.log(1.0), np.log(10)),
            # scale_pos_weight: 类别平衡，围绕 1.0 小范围探索
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_andro", 0.8, 1.2),
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_desc_andro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_andro", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_desc_andro', ['rbf', 'linear', 'poly']),
            'class_weight': hp.choice('cw_svc_clf_desc_andro', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_desc_andro', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_andro', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_desc_andro', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_andro', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_andro', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_andro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_andro', ['Balanced', 'SqrtBalanced', None]),
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_andro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_andro", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_andro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_andro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_andro', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_desc_andro', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_andro", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_andro", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_andro", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_andro", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_andro", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_andro", 5, 30, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_andro", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_andro', ['balanced', None]),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_andro", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_andro", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_andro", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_andro", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_andro", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_andro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_andro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_andro", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_andro", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_andro", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_andro", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_andro", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_andro", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_andro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_andro", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_andro', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_andro', ['balanced', None]),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_andro", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_andro", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_andro', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_andro', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_andro', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_andro', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_andro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_andro', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_andro", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_andro", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_andro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_andro", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_andro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_andro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_andro', ['balanced', None]),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_andro", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_andro", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_andro", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_andro", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_andro", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_andro", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_andro", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_andro', ['balanced', None]),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_andro", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_andro", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_andro", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_andro", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_andro", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_andro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_andro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_andro", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_andro", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_andro", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_andro", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_andro", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_andro", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_andro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_andro", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_andro', ['rbf', 'linear', 'poly']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_andro', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_andro', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_andro", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_andro", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_andro', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_andro', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_andro', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_andro', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_andro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_andro', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_andro", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_andro", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_andro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_andro", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_andro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_andro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_andro', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_andro', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_andro", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_andro", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_andro", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_andro", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_andro", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_maccs_andro', ['balanced', None]),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_andro", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_andro", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_andro", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_andro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_andro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_andro", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_andro", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_andro", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_andro", 0.8, 1.2),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_andro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_andro", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_andro', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_andro', ['balanced', None]),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_andro', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_andro', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_andro', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_andro', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_andro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_andro', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_andro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_andro", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_andro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_andro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_andro', ['balanced', None]),
        }
    }
}
# ==========================================================================
# 以上是 Androgen_Receptor_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: 25_3hapatotoxicity_C_cleaned
# 样本数量: 2586 (大型)
# 类别不平衡比例: 类别平衡
# 基线表现: 非常严重的过拟合。
#
# 策略: 大型数据集+严重过拟合 -> 强力控制过拟合 + 探索性类别加权
# ==========================================================================

HYPER_PARAMS_25_3hapatotoxicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_desc_hepa", 100, 1500, 50),
            # 深度: 强力控制，上限设为中等
            "max_depth": hp.quniform("max_depth_rf_clf_desc_hepa", 5, 14, 1),
            # 分裂/叶节点样本数: 提高下限
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_hepa", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_hepa", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_desc_hepa", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_desc_hepa', ['balanced', None]),
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_hepa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_hepa", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_hepa", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_hepa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_hepa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_desc_hepa", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_hepa", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_hepa", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_hepa", 0.8, 1.2),
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_desc_hepa", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_hepa", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_desc_hepa', ['rbf', 'linear', 'poly']),
            'class_weight': hp.choice('cw_svc_clf_desc_hepa', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_desc_hepa', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_hepa', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_desc_hepa', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_hepa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_hepa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_hepa', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_hepa', ['Balanced', 'SqrtBalanced', None]),
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_hepa", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_hepa", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_hepa', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_hepa', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_hepa', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_desc_hepa', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_hepa", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_hepa", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_hepa", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_hepa", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_hepa", 5, 30, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_hepa", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_hepa', ['balanced', None]),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_hepa", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_hepa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_hepa", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_hepa", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_hepa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_hepa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_hepa", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_hepa", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_hepa", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_hepa", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_hepa", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_hepa", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_hepa", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_hepa', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_hepa', ['balanced', None]),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_hepa", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_hepa', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_hepa', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_hepa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_hepa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_hepa', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_hepa', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_hepa", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_hepa", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_hepa", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_hepa', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_hepa', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_hepa', ['balanced', None]),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_hepa", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_hepa", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_hepa", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_hepa", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_hepa", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_hepa", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_hepa', ['balanced', None]),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_hepa", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_hepa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_hepa", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_hepa", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_hepa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_hepa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_hepa", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_hepa", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_hepa", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_hepa", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_hepa", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_hepa", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_hepa", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_hepa', ['rbf', 'linear', 'poly']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_hepa', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_hepa', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_hepa", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_hepa', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_hepa', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_hepa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_hepa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_hepa', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_hepa', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_hepa", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_hepa", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_hepa", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_hepa', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_hepa', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_hepa', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_hepa', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_hepa", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_hepa", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_hepa", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_hepa", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_hepa", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_maccs_hepa', ['balanced', None]),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_hepa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_hepa", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_hepa", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_hepa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_hepa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_hepa", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_hepa", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_hepa", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_hepa", 0.8, 1.2),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_hepa", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_hepa", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_hepa', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_hepa', ['balanced', None]),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_hepa', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_hepa', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_hepa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_hepa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_hepa', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_hepa', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_hepa", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_hepa", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_hepa', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_hepa', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_hepa', ['balanced', None]),
        }
    }
}
# ==========================================================================
# 以上是 25_3hapatotoxicity_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: respiratory_toxicity_C_cleaned
# 样本数量: 2517 (大型)
# 类别不平衡比例: 类别平衡
# 基线表现: 极端严重的过拟合，但整体性能极好。
#
# 策略: 大型数据集+极端过拟合 -> 最强力控制过拟合 + 探索性类别加权
# ==========================================================================

HYPER_PARAMS_respiratory_toxicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线极端过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_desc_resp", 100, 1200, 50),
            # 深度: 最强力控制，上限非常低
            "max_depth": hp.quniform("max_depth_rf_clf_desc_resp", 4, 10, 1),
            # 分裂/叶节点样本数: 大幅提高下限
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_resp", 15, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_resp", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_desc_resp", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_desc_resp', ['balanced', None]),
        },

        # --- XGBClassifier 模型参数 (基线极端过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_resp", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_resp", 3, 7, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_resp", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_resp", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_resp", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_desc_resp", 0.5, 8.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_resp", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_resp", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_resp", 0.8, 1.2),
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_desc_resp", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_resp", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_desc_resp', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_desc_resp', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_desc_resp', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_resp', 100, 1200, 50),
            'depth': hp.quniform('depth_cat_clf_desc_resp', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_resp', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_resp', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_resp', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_resp', ['Balanced', 'SqrtBalanced', None]),
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_resp", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_resp", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_resp', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_resp', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_resp', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_desc_resp', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_resp", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_resp", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_resp", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_resp", 4, 10, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_resp", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_resp", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_resp", ['sqrt', 'log2', 0.2, 0.4]),
            'class_weight': hp.choice('cw_rf_clf_morgan_resp', ['balanced', None]),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_resp", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_resp", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_resp", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_resp", 2, 6, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_resp", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_resp", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_resp", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_resp", 0.5, 8.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_resp", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_resp", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_resp", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_resp", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_resp", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_resp", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_resp", np.log(1e-7), np.log(0.01)),
            'kernel': hp.choice('kernel_svc_clf_morgan_resp', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_resp', ['balanced', None]),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_resp", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_resp", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_resp', 100, 1200, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_resp', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_resp', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_resp', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_resp', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_resp', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_resp", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_resp", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_resp", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_resp", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_resp', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_resp', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_resp', ['balanced', None]),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_resp", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_resp", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_resp", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_resp", 4, 10, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_resp", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_resp", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_resp", ['sqrt', 'log2', 0.2, 0.4]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_resp', ['balanced', None]),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_resp", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_resp", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_resp", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_resp", 2, 6, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_resp", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_resp", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_resp", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_resp", 0.5, 8.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_resp", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_resp", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_resp", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_resp", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_resp", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_resp", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_resp", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_resp', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_resp', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_resp', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_resp", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_resp", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_resp', 100, 1200, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_resp', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_resp', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_resp', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_resp', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_resp', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_resp", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_resp", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_resp", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_resp", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_resp', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_resp', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_resp', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_resp', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_resp", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_resp", 4, 10, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_resp", 15, 60, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_resp", 10, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_maccs_resp", ['sqrt', 'log2', 0.2, 0.4]),
            'class_weight': hp.choice('cw_rf_clf_maccs_resp', ['balanced', None]),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_resp", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_resp", 2, 6, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_resp", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_resp", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_resp", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_resp", 0.5, 8.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_resp", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_resp", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_resp", 0.8, 1.2),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_resp", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_resp", np.log(1e-7), np.log(0.01)),
            'kernel': hp.choice('kernel_svc_clf_maccs_resp', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_resp', ['balanced', None]),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_resp', 100, 1200, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_resp', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_resp', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_resp', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_resp', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_resp', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_resp", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_resp", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_resp', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_resp', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_resp', ['balanced', None]),
        }
    }
}
# ==========================================================================
# 以上是 respiratory_toxicity_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: Estrogen_Receptor_α_C_cleaned
# 样本数量: 2379 (大型)
# 类别不平衡比例: 严重不平衡 (验证集 F1=0, AUC=0.5)
# 基线表现: 非常严重的过拟合，模型在验证集上完全失效。
#
# 策略: 大型数据集+严重过拟合+严重不平衡 -> 强力控制过拟合 + 强制类别加权
# ==========================================================================

HYPER_PARAMS_Estrogen_Receptor_α_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_desc_estro_a", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_desc_estro_a", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_estro_a", 8, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_estro_a", 4, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_desc_estro_a", ['sqrt', 'log2', 0.5]),
            # class_weight: 严重不平衡，强制使用 'balanced'
            'class_weight': hp.choice('cw_rf_clf_desc_estro_a', ['balanced']),
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_estro_a", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_estro_a", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_estro_a", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_estro_a", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_estro_a", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_desc_estro_a", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_estro_a", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_estro_a", np.log(1.0), np.log(15)),
            # scale_pos_weight: 严重不平衡，探索较宽的加权范围
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_estro_a", 2.0, 8.0),
        },

        # --- SVC 模型参数 (基线验证集失效) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_desc_estro_a", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_estro_a", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_desc_estro_a', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_desc_estro_a', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_desc_estro_a', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线验证集失效) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_estro_a', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_desc_estro_a', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_estro_a', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_estro_a', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_estro_a', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_estro_a', ['Balanced', 'SqrtBalanced']),
        },

        # --- LogisticRegression 模型参数 (基线验证集失效) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_estro_a", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_estro_a", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_estro_a', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_estro_a', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_estro_a', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_desc_estro_a', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_estro_a", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_estro_a", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_estro_a", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_estro_a", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_estro_a", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_estro_a", 8, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_estro_a", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_estro_a', ['balanced']),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_estro_a", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_estro_a", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_estro_a", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_estro_a", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_estro_a", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_estro_a", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_estro_a", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_estro_a", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_estro_a", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_estro_a", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_estro_a", 2.0, 8.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_estro_a", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_estro_a", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_estro_a", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_estro_a", np.log(1e-7), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_estro_a', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_estro_a', ['balanced']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_estro_a", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_estro_a", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_estro_a', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_estro_a', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_estro_a', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_estro_a', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_estro_a', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_estro_a', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_estro_a", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_estro_a", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_estro_a", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_estro_a", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_estro_a', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_estro_a', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_estro_a', ['balanced']),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_estro_a", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_estro_a", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_estro_a", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_estro_a", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_estro_a", 8, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_estro_a", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_estro_a", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_estro_a', ['balanced']),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_estro_a", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_estro_a", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_estro_a", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_estro_a", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_estro_a", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_estro_a", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_estro_a", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_estro_a", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_estro_a", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_estro_a", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_estro_a", 2.0, 8.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_estro_a", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_estro_a", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_estro_a", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_estro_a", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_estro_a', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_estro_a', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_estro_a', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_estro_a", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_estro_a", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_estro_a', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_estro_a', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_estro_a', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_estro_a', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_estro_a', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_estro_a', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_estro_a", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_estro_a", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_estro_a", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_estro_a", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_estro_a', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_estro_a', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_estro_a', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_estro_a', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_estro_a", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_estro_a", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_estro_a", 8, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_estro_a", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_maccs_estro_a", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_maccs_estro_a', ['balanced']),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_estro_a", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_estro_a", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_estro_a", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_estro_a", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_estro_a", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_estro_a", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_estro_a", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_estro_a", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_estro_a", 2.0, 8.0),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_estro_a", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_estro_a", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_estro_a', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_estro_a', ['balanced']),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_estro_a', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_estro_a', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_estro_a', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_estro_a', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_estro_a', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_estro_a', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_estro_a", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_estro_a", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_estro_a', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_estro_a', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_estro_a', ['balanced']),
        }
    }
}
# ==========================================================================
# 以上是 Estrogen_Receptor_α_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: reproductive_toxicity_C_cleaned
# 样本数量: 2040 (大型)
# 类别不平衡比例: 类别平衡
# 基线表现: 非常严重的过拟合，但整体性能潜力良好。
#
# 策略: 大型数据集+严重过拟合 -> 强力控制过拟合 + 探索性类别加权
# ==========================================================================

HYPER_PARAMS_reproductive_toxicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_desc_repro", 100, 1500, 50),
            # 深度: 强力控制，上限设为中等
            "max_depth": hp.quniform("max_depth_rf_clf_desc_repro", 5, 14, 1),
            # 分裂/叶节点样本数: 提高下限
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_repro", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_repro", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_desc_repro", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_desc_repro', ['balanced', None]),
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_repro", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_repro", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_repro", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_repro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_repro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_desc_repro", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_repro", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_repro", np.log(1.0), np.log(10)),
            # scale_pos_weight: 类别平衡，围绕 1.0 小范围探索
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_repro", 0.8, 1.2),
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_desc_repro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_repro", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_desc_repro', ['rbf', 'linear', 'poly']),
            'class_weight': hp.choice('cw_svc_clf_desc_repro', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_desc_repro', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_repro', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_desc_repro', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_repro', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_repro', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_repro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_repro', ['Balanced', 'SqrtBalanced', None]),
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_repro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_repro", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_repro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_repro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_repro', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_desc_repro', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_repro", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_repro", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_repro", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_repro", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_repro", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_repro", 5, 30, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_repro", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_repro', ['balanced', None]),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_repro", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_repro", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_repro", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_repro", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_repro", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_repro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_repro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_repro", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_repro", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_repro", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_repro", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_repro", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_repro", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_repro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_repro", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_repro', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_repro', ['balanced', None]),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_repro", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_repro", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_repro', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_repro', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_repro', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_repro', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_repro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_repro', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_repro", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_repro", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_repro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_repro", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_repro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_repro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_repro', ['balanced', None]),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_repro", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_repro", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_repro", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_repro", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_repro", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_repro", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_repro", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_repro', ['balanced', None]),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_repro", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_repro", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_repro", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_repro", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_repro", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_repro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_repro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_repro", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_repro", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_repro", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_repro", 0.8, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_repro", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_repro", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_repro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_repro", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_repro', ['rbf', 'linear', 'poly']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_repro', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_repro', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_repro", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_repro", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_repro', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_repro', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_repro', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_repro', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_repro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_repro', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_repro", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_repro", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_repro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_repro", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_repro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_repro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_repro', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_repro', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_repro", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_repro", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_repro", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_repro", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_repro", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_maccs_repro', ['balanced', None]),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_repro", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_repro", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_repro", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_repro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_repro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_repro", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_repro", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_repro", np.log(1.0), np.log(10)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_repro", 0.8, 1.2),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_repro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_repro", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_repro', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_repro', ['balanced', None]),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_repro', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_repro', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_repro', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_repro', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_repro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_repro', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_repro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_repro", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_repro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_repro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_repro', ['balanced', None]),
        }
    }
}
# ==========================================================================
# 以上是 reproductive_toxicity_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: skin_corrosion_C_cleaned
# 样本数量: 1931 (大型)
# 类别不平衡比例: 严重不平衡
# 基线表现: 非常严重的过拟合，少数类预测能力差 (低 F1)。
#
# 策略: 大型数据集+严重过拟合+严重不平衡 -> 强力控制过拟合 + 强制类别加权
# ==========================================================================

HYPER_PARAMS_skin_corrosion_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_desc_skin", 100, 1500, 50),
            # 深度: 强力控制，上限设为中低
            "max_depth": hp.quniform("max_depth_rf_clf_desc_skin", 4, 12, 1),
            # 分裂/叶节点样本数: 大幅提高下限
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_skin", 10, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_skin", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_desc_skin", ['sqrt', 'log2', 0.5]),
            # class_weight: 严重不平衡，强制使用 'balanced'
            'class_weight': hp.choice('cw_rf_clf_desc_skin', ['balanced']),
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_skin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_skin", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_skin", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_skin", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_skin", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_desc_skin", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_skin", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_skin", np.log(1.0), np.log(15)),
            # scale_pos_weight: 严重不平衡，探索较宽的加权范围
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_skin", 2.0, 8.0),
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_desc_skin", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_skin", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_desc_skin', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_desc_skin', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_desc_skin', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_skin', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_desc_skin', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_skin', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_skin', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_skin', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_skin', ['Balanced', 'SqrtBalanced']),
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_skin", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_skin", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_skin', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_skin', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_skin', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_desc_skin', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_skin", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_skin", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_skin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_skin", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_skin", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_skin", 8, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_skin", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_skin', ['balanced']),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_skin", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_skin", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_skin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_skin", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_skin", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_skin", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_skin", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_skin", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_skin", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_skin", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_skin", 2.0, 8.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_skin", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_skin", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_skin", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_skin", np.log(1e-7), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_skin', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_skin', ['balanced']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_skin", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_skin", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_skin', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_skin', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_skin', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_skin', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_skin', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_skin', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_skin", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_skin", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_skin", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_skin", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_skin', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_skin', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_skin', ['balanced']),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_skin", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_skin", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_skin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_skin", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_skin", 8, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_skin", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_skin", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_skin', ['balanced']),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_skin", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_skin", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_skin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_skin", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_skin", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_skin", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_skin", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_skin", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_skin", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_skin", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_skin", 2.0, 8.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_skin", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_skin", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_skin", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_skin", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_skin', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_skin', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_skin', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_skin", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_skin", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_skin', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_skin', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_skin', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_skin', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_skin', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_skin', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_skin", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_skin", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_skin", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_skin", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_skin', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_skin', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_skin', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_skin', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_skin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_skin", 4, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_skin", 8, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_skin", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_maccs_skin", ['sqrt', 'log2', 0.5, 0.7]),
            'class_weight': hp.choice('cw_rf_clf_maccs_skin', ['balanced']),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_skin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_skin", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_skin", np.log(0.01), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_skin", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_skin", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_skin", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_skin", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_skin", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_skin", 2.0, 8.0),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_skin", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_skin", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_skin', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_skin', ['balanced']),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_skin', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_skin', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_skin', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_skin', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_skin', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_skin', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_skin", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_skin", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_skin', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_skin', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_skin', ['balanced']),
        }
    }
}
# ==========================================================================
# 以上是 skin_corrosion_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: 24_6carcinogenicity_C_cleaned
# 样本数量: 1697 (大型)
# 类别不平衡比例: 中度到严重不平衡
# 基线表现: 非常严重的过拟合，测试集 F1 分数低。
#
# 策略: 大型数据集+严重过拟合 -> 强力控制过拟合 + 强制类别加权
# ==========================================================================

HYPER_PARAMS_24_6carcinogenicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_desc_carc", 100, 1200, 50),
            # 深度: 强力控制，上限设为中低
            "max_depth": hp.quniform("max_depth_rf_clf_desc_carc", 4, 10, 1),
            # 分裂/叶节点样本数: 大幅提高下限
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_carc", 10, 40, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_carc", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_desc_carc", ['sqrt', 'log2', 0.5]),
            # class_weight: 严重不平衡，强制使用 'balanced'
            'class_weight': hp.choice('cw_rf_clf_desc_carc', ['balanced']),
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_carc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_carc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_carc", np.log(0.005), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_carc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_carc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_desc_carc", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_carc", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_carc", np.log(1.0), np.log(15)),
            # scale_pos_weight: 不平衡比例未知，但问题严重，探索一个较宽的范围
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_carc", 1.5, 5.0),
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_desc_carc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_carc", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_desc_carc', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_desc_carc', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_desc_carc', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_carc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_desc_carc', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_carc', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_carc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_carc', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_carc', ['Balanced', 'SqrtBalanced']),
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_carc", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_carc", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_carc', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_carc', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_carc', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_desc_carc', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_carc", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_carc", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_carc", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_carc", 4, 10, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_carc", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_carc", 8, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_carc", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_carc', ['balanced']),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_carc", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_carc", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_carc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_carc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_carc", np.log(0.005), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_carc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_carc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_carc", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_carc", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_carc", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_carc", 1.5, 5.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_carc", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_carc", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_carc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_carc", np.log(1e-7), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_carc', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_carc', ['balanced']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_carc", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_carc", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_carc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_carc', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_carc', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_carc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_carc', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_carc', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_carc", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_carc", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_carc", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_carc", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_carc', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_carc', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_carc', ['balanced']),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_carc", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_carc", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_carc", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_carc", 4, 10, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_carc", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_carc", 8, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_carc", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_carc', ['balanced']),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_carc", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_carc", 100, 5000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_carc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_carc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_carc", np.log(0.005), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_carc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_carc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_carc", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_carc", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_carc", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_carc", 1.5, 5.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_carc", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_carc", 100, 5000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_carc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_carc", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_carc', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_carc', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_carc', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_carc", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_carc", 100, 5000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_carc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_carc', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_carc', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_carc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_carc', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_carc', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_carc", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_carc", 100, 5000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_carc", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_carc", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_carc', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_carc', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_carc', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_carc', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_carc", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_carc", 4, 10, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_carc", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_carc", 8, 40, 2),
            "max_features": hp.choice("max_features_rf_clf_maccs_carc", ['sqrt', 'log2', 0.5]),
            'class_weight': hp.choice('cw_rf_clf_maccs_carc', ['balanced']),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_carc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_carc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_carc", np.log(0.005), np.log(0.2)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_carc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_carc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_carc", 0.2, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_carc", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_carc", np.log(1.0), np.log(15)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_carc", 1.5, 5.0),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_carc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_carc", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_carc', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_carc', ['balanced']),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_carc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_carc', 3, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_carc', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_carc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_carc', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_carc', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_carc", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_carc", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_carc', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_carc', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_carc', ['balanced']),
        }
    }
}
# ==========================================================================
# 以上是 24_6carcinogenicity_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: neurotoxicity_C_cleaned
# 样本数量: 681 (中型)
# 类别不平衡比例: 严重不平衡
# 基线表现: 极端过拟合，模型在验证/测试集上完全失效 (AUC=0.5)。
#
# 策略: 中型数据集+极端过拟合+严重不平衡 -> 最强力控制过拟合 + 强制类别加权
# ==========================================================================

HYPER_PARAMS_neurotoxicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线极端过拟合) ---\
        "RandomForestClassifier": {
            # 树数量: 中型数据集，通用范围
            "n_estimators": hp.quniform("n_est_rf_clf_desc_neuro", 100, 1000, 50),
            # 深度: 最强力控制，上限非常低
            "max_depth": hp.quniform("max_depth_rf_clf_desc_neuro", 3, 8, 1),
            # 分裂/叶节点样本数: 大幅提高下限以最强力抑制过拟合
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_neuro", 15, 50, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_neuro", 10, 40, 1),
            # 特征采样: 探索较小的特征比例
            "max_features": hp.choice("max_features_rf_clf_desc_neuro", ['sqrt', 'log2', 0.3, 0.5]),
            # class_weight: 严重不平衡，强制使用 'balanced'
            'class_weight': hp.choice('cw_rf_clf_desc_neuro', ['balanced']),
        },

        # --- XGBClassifier 模型参数 (基线极端过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_neuro", 100, 1200, 50),
            # 深度: 最强力控制，上限非常低
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_neuro", 2, 6, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_neuro", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_neuro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_neuro", 0.6, 1.0),
            # gamma: 提高下限以增强正则化
            'gamma': hp.uniform("gamma_xgb_clf_desc_neuro", 0.5, 8.0),
            # 正则化: 探索更强的正则化
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_neuro", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_neuro", np.log(2.0), np.log(20)),
            # scale_pos_weight: 严重不平衡，探索较宽的加权范围
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_neuro", 2.0, 10.0),
        },

        # --- SVC 模型参数 (基线极端过拟合) ---\
        "SVC": {
            # C: 强力正则化，上限很低
            "C": hp.loguniform("C_svc_clf_desc_neuro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_neuro", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_desc_neuro', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_desc_neuro', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_desc_neuro', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线极端过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_neuro', 100, 1200, 50),
            'depth': hp.quniform('depth_cat_clf_desc_neuro', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_neuro', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_neuro', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_neuro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_neuro', ['Balanced', 'SqrtBalanced']),
        },

        # --- LogisticRegression 模型参数 (基线极端过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_neuro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_neuro", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_neuro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_neuro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_neuro', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_desc_neuro', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_neuro", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_neuro", 100, 4000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_neuro", 100, 800, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_neuro", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_neuro", 15, 60, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_neuro", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_neuro", ['sqrt', 'log2', 0.2, 0.4]),
            'class_weight': hp.choice('cw_rf_clf_morgan_neuro', ['balanced']),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_neuro", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_neuro", 100, 4000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_neuro", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_neuro", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_neuro", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_neuro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_neuro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_neuro", 0.5, 8.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_neuro", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_neuro", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_neuro", 2.0, 10.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_neuro", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_neuro", 100, 4000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_neuro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_neuro", np.log(1e-7), np.log(0.01)),
            'kernel': hp.choice('kernel_svc_clf_morgan_neuro', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_neuro', ['balanced']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_neuro", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_neuro", 100, 4000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_neuro', 100, 1200, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_neuro', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_neuro', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_neuro', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_neuro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_neuro', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_neuro", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_neuro", 100, 4000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_neuro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_neuro", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_neuro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_neuro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_neuro', ['balanced']),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_neuro", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_neuro", 100, 4000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_neuro", 100, 800, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_neuro", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_neuro", 15, 60, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_neuro", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_neuro", ['sqrt', 'log2', 0.2, 0.4]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_neuro', ['balanced']),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_neuro", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_neuro", 100, 4000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_neuro", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_neuro", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_neuro", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_neuro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_neuro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_neuro", 0.5, 8.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_neuro", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_neuro", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_neuro", 2.0, 10.0),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_neuro", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_neuro", 100, 4000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_neuro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_neuro", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_neuro', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_neuro', ['balanced']),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_neuro', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_neuro", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_neuro", 100, 4000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_neuro', 100, 1200, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_neuro', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_neuro', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_neuro', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_neuro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_neuro', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_neuro", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_neuro", 100, 4000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_neuro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_neuro", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_neuro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_neuro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_neuro', ['balanced']),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_neuro', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_neuro", 100, 800, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_neuro", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_neuro", 15, 60, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_neuro", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_neuro", ['sqrt', 'log2', 0.2, 0.4]),
            'class_weight': hp.choice('cw_rf_clf_maccs_neuro', ['balanced']),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_neuro", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_neuro", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_neuro", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_neuro", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_neuro", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_neuro", 0.5, 8.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_neuro", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_neuro", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_neuro", 2.0, 10.0),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_neuro", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_neuro", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_neuro', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_neuro', ['balanced']),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_neuro', 100, 1200, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_neuro', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_neuro', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_neuro', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_neuro', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_neuro', ['Balanced', 'SqrtBalanced']),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_neuro", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_neuro", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_neuro', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_neuro', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_neuro', ['balanced']),
        }
    }
}
# ==========================================================================
# 以上是 neurotoxicity_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version B: 二分类问题超参数搜索空间 (根据基线分析调整)
# 针对数据集: cytotoxicity_C_cleaned
# 样本数量: 342 (小型)
# 类别不平衡比例: 中度不平衡，正样本为多数类
# 基线表现: 极端严重的过拟合。
#
# 策略: 小型数据集 -> 最强力的过拟合控制 + 探索性类别加权
# ==========================================================================

HYPER_PARAMS_cytotoxicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线极端过拟合) ---\
        "RandomForestClassifier": {
            # 树数量: 小型数据集，减少上限
            "n_estimators": hp.quniform("n_est_rf_clf_desc_cyto", 100, 800, 50),
            # 深度: 最强力控制，上限非常低
            "max_depth": hp.quniform("max_depth_rf_clf_desc_cyto", 3, 7, 1),
            # 分裂/叶节点样本数: 大幅提高下限以最强力抑制过拟合
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_cyto", 15, 50, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_cyto", 10, 40, 1),
            # 特征采样: 探索较小的特征比例
            "max_features": hp.choice("max_features_rf_clf_desc_cyto", ['sqrt', 'log2', 0.3, 0.5]),
            # class_weight: 探索加权与否
            'class_weight': hp.choice('cw_rf_clf_desc_cyto', ['balanced', None]),
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_cyto", 100, 1000, 50),
            # 深度: 最强力控制，上限非常低
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_cyto", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_cyto", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_desc_cyto", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_cyto", 0.6, 1.0),
            # gamma: 提高下限以增强正则化
            'gamma': hp.uniform("gamma_xgb_clf_desc_cyto", 0.5, 5.0),
            # 正则化: 探索更强的正则化
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_cyto", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_cyto", np.log(2.0), np.log(20)),
            # scale_pos_weight: 正样本多数，探索小于1的加权值
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_cyto", 0.7, 1.2),
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            # C: 强力正则化，上限很低
            "C": hp.loguniform("C_svc_clf_desc_cyto", np.log(0.001), np.log(0.5)),
            "gamma": hp.loguniform("gamma_svc_clf_desc_cyto", np.log(1e-5), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_desc_cyto', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_desc_cyto', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_desc_cyto', ['standard', 'minmax', 'maxabs', 'robust']),
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_desc_cyto', 100, 1000, 50),
            # 深度: 最强力控制，上限非常低
            'depth': hp.quniform('depth_cat_clf_desc_cyto', 3, 6, 1),
            # l2_leaf_reg: 大幅提高下限
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_cyto', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_desc_cyto', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_cyto', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_desc_cyto', ['Balanced', 'SqrtBalanced', None]),
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_desc_cyto", np.log(0.001), np.log(0.5)),
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_cyto", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_desc_cyto', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_cyto', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_cyto', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_desc_cyto', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_cyto", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_cyto", 100, 3000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_cyto", 100, 800, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_cyto", 3, 7, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_cyto", 15, 60, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_cyto", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_cyto", ['sqrt', 'log2', 0.2, 0.3]),
            'class_weight': hp.choice('cw_rf_clf_morgan_cyto', ['balanced', None]),
         },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_cyto", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_cyto", 100, 3000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_cyto", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_cyto", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_cyto", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_cyto", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_cyto", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_cyto", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_cyto", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_cyto", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_cyto", 0.7, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_cyto", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_cyto", 100, 3000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_cyto", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_cyto", np.log(1e-7), np.log(0.01)),
            'kernel': hp.choice('kernel_svc_clf_morgan_cyto', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_cyto', ['balanced', None]),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_cyto", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_cyto", 100, 3000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_cyto', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_cyto', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_cyto', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_cyto', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_cyto', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_cyto', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_cyto", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_cyto", 100, 3000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_cyto", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_cyto", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_cyto', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_cyto', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_cyto', ['balanced', None]),
        }
    },

    # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         "RandomForestClassifier": {
            "radius": hp.quniform("radius_rf_clf_morgan_c_cyto", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_cyto", 100, 3000, 100),
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_cyto", 100, 800, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_cyto", 3, 7, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_cyto", 15, 50, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_cyto", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_cyto", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_morgan_c_cyto', ['balanced', None]),
        },
        "XGBClassifier": {
            "radius": hp.quniform("radius_xgb_clf_morgan_c_cyto", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_cyto", 100, 3000, 100),
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_cyto", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_cyto", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_cyto", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_cyto", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_cyto", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_cyto", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_cyto", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_cyto", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_cyto", 0.7, 1.2),
        },
        "SVC": {
            "radius": hp.quniform("radius_svc_clf_morgan_c_cyto", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_cyto", 100, 3000, 100),
            "C": hp.loguniform("C_svc_clf_morgan_c_cyto", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_cyto", np.log(1e-5), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_cyto', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_morgan_c_cyto', ['balanced', None]),
            'scaler': hp.choice('scaler_svc_clf_morgan_c_cyto', ['standard', 'minmax', 'maxabs', 'robust']),
        },
        "CatBoostClassifier": {
            "radius": hp.quniform("radius_cat_clf_morgan_c_cyto", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_cyto", 100, 3000, 100),
            'iterations': hp.quniform('iter_cat_clf_morgan_c_cyto', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_cyto', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_cyto', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_cyto', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_cyto', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_cyto', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "radius": hp.quniform("radius_logreg_clf_morgan_c_cyto", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_cyto", 100, 3000, 100),
            "C": hp.loguniform("C_logreg_clf_morgan_c_cyto", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_cyto", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_cyto', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_cyto', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_cyto', ['balanced', None]),
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_cyto', ['standard', 'minmax', 'maxabs', 'robust']),
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_cyto", 100, 800, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_cyto", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_cyto", 10, 50, 2),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_cyto", 5, 30, 2),
            "max_features": hp.choice("max_features_rf_clf_maccs_cyto", ['sqrt', 'log2', 0.3, 0.5]),
            'class_weight': hp.choice('cw_rf_clf_maccs_cyto', ['balanced', None]),
        },
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_cyto", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_cyto", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_cyto", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_cyto", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_cyto", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_cyto", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_cyto", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_cyto", np.log(2.0), np.log(20)),
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_cyto", 0.7, 1.2),
        },
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_cyto", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_maccs_cyto", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_cyto', ['rbf', 'linear']),
            'class_weight': hp.choice('cw_svc_clf_maccs_cyto', ['balanced', None]),
        },
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_cyto', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_cyto', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_cyto', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_cyto', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_cyto', 0, 2.0),
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_cyto', ['Balanced', 'SqrtBalanced', None]),
        },
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_cyto", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_cyto", 5000, 20000, 1000),
            'solver_config': hp.choice('solver_config_logreg_maccs_cyto', [
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_cyto', [{'penalty': 'l1'}, {'penalty': 'l2'}])
                },
                {
                    'solver': 'lbfgs',
                    'penalty_config': {'penalty': 'l2'}
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_cyto', ['balanced', None]),
        }
    }
}
# ==========================================================================
# 以上是 cytotoxicity_C_cleaned 数据集的超参数搜索空间  

# ==========================================================================
# R-dataset

# ==========================================================================
# Version A: 二分类问题超参数搜索空间
# 针对数据集: aero_bio_C_cleaned
# 样本数量: 5772 (大型数据集)
# 类别不平衡比例: 负样本 : 正样本 ≈ 1.89 : 1 (中等不平衡)
# 基线表现: 普遍有过拟合，AUC 中等，不加权时 Recall/F1 偏低。
#
# 策略: 大型数据集+有过拟合 -> 相对宽松的过拟合控制边界 + 探索类别加权
# ==========================================================================

HYPER_PARAMS_aero_bio_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- SVC 模型参数 (基线有过拟合, Default C=1.0, gamma='scale') ---\
        "SVC": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_svc_clf_desc_abc", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # gamma: 默认 'scale'。探索对数尺度范围，上限降低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_abc", np.log(1e-6), np.log(0.5)), # 上限设为 0.5
            # kernel: 探索不同核
            'kernel': hp.choice('kernel_svc_clf_desc_abc', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_svc_clf_desc_abc', ['balanced', None]),
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_abc', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 probability=True, random_state 在目标函数中
        },

        # --- RandomForestClassifier 模型参数 (基线有过拟合, Default max_depth=16, min_samples_leaf=1) ---\
        "RandomForestClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_abc", 100, 1500, 50),
            # 深度: 默认 16。有过拟合，相对宽松控制，上限设为较高。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_abc", 5, 18, 1), # 相比默认稍放宽
            # 分裂所需样本数: 默认 2。提高下限以抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_abc", 3, 25, 1), # 相比默认下限提高
            # 叶节点所需样本数: 默认 1。提高下限以抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_abc", 2, 20, 1),  # 相比默认下限提高
            # 特征采样: 探索不同比例，sqrt 是默认起点
            "max_features": hp.choice("max_features_rf_clf_desc_abc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_rf_clf_desc_abc', ['balanced', None]),
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线有过拟合, Default max_depth=6, gamma=0, reg_alpha=0) ---\
        "XGBClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_abc", 100, 2000, 50),
            # 深度: 默认 6。有过拟合，相对宽松控制，上限设为中等。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_abc", 3, 10, 1), # 上限设为 10
            # 学习率: 宽泛对数范围
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_abc", np.log(0.005), np.log(0.3)),
            # 子采样: 探索不同比例，控制过拟合
            'subsample': hp.uniform("subsample_xgb_clf_desc_abc", 0.5, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_abc", 0.5, 1.0),
            # gamma: 默认 0。提高下限以增强正则化，探索更大的 gamma 值。
            'gamma': hp.uniform("gamma_xgb_clf_desc_abc", 0.0, 3.0),
            # 正则化 (alpha/lambda): 默认 0/1。对数尺度探索更强正则化。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_abc", np.log(1e-4), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_abc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡 (1.89:1)。探索类别加权，范围围绕 1.89。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_abc", 1.5, 2.5), # 范围围绕 1.89
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },



        # --- CatBoostClassifier 模型参数 (基线有过拟合, Default depth=6/8/16, l2_leaf_reg=3.0) ---\
        "CatBoostClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_abc', 100, 1500, 50),
            # 深度: 默认 6/8。有过拟合，相对宽松控制，上限设为中等。
            'depth': hp.quniform('depth_cat_clf_desc_abc', 4, 8, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_abc', np.log(1.0), np.log(30)), # 下限设为 1.0
            'learning_rate': hp.loguniform('lr_cat_clf_desc_abc', np.log(0.005), np.log(0.2)),
             # Bagging temperature: 探索不同值
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_abc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_abc', ['Balanced', 'SqrtBalanced']),
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- LogisticRegression 模型参数 (基线有过拟合, Default C=1.0, max_iter=100) ---\
        "LogisticRegression": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_logreg_clf_desc_abc", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # max_iter: 默认 100 (非常低)。必须设置高上限以保证收敛。
            #"max_iter": hp.quniform("max_iter_logreg_clf_desc_abc", 10000, 30000, 1000), # 提高上限
             'solver_config': hp.choice('solver_config_logreg', [
                    # --- 分支 1: 使用 'saga' 求解器 ---
                    {
                        'solver': 'saga',
                        # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                        'penalty_config': hp.choice('penalty_saga', [
                            {'penalty': 'l1'},
                            {'penalty': 'l2'}
                            # 如果想探索 elasticnet，可以添加下面的结构
                            # {'penalty': 'elasticnet', 'l1_ratio': hp.uniform('l1_ratio_saga', 0, 1)}
                        ])
                    },
                    # --- 分支 2: 使用 'lbfgs' 求解器 ---
                    {
                        'solver': 'lbfgs',
                        # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                        'penalty_config': {
                            'penalty': 'l2'
                        }
                    }
                ]),
             'class_weight': hp.choice('cw_logreg_clf_desc_abc', ['balanced', None]),
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_abc', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 penalty='l2', solver='qn' 等在目标函数中
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 (高维稀疏) ===
    'Morgan': {
         # --- RandomForestClassifier 模型参数 (基线有过拟合) ---\
         "RandomForestClassifier": {
            # 指纹参数: 固定范围 (按你的要求)
            "radius": hp.quniform("radius_rf_clf_morgan_abc", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_abc", 100, 5000, 100),
            # 模型参数: 有过拟合，相对宽松控制
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_abc", 100, 1500, 50),
            # 深度: 中等上限
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_abc", 5, 14, 1),
            # 分裂/叶节点样本数: 提高下限以抑制过拟合
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_abc", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_abc", 3, 25, 1),
            # 特征采样: 探索不同比例
            "max_features": hp.choice("max_features_rf_clf_morgan_abc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_abc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
         },

        # --- XGBClassifier 模型参数 (基线有过拟合) ---\
        "XGBClassifier": {
            # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_abc", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_abc", 100, 5000, 100),
            # 模型参数: 有过拟合，相对宽松控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_abc", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_abc", 3, 10, 1), # 上限设为 10
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_abc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_abc", 0.5, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_abc", 0.5, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_abc", 0.0, 3.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_abc", np.log(1e-4), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_abc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.89。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_abc", 1.5, 2.5),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_abc", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_abc", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_abc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_abc", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_abc', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_abc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线有过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_abc", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_abc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_abc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_abc', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_abc', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_abc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_abc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_abc', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_abc", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_abc", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_abc", np.log(0.001), np.log(1.0)),
            #"max_iter": hp.quniform("max_iter_logreg_clf_morgan_abc", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg', [
                    # --- 分支 1: 使用 'saga' 求解器 ---
                    {
                        'solver': 'saga',
                        # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                        'penalty_config': hp.choice('penalty_saga', [
                            {'penalty': 'l1'},
                            {'penalty': 'l2'}
                            # 如果想探索 elasticnet，可以添加下面的结构
                            # {'penalty': 'elasticnet', 'l1_ratio': hp.uniform('l1_ratio_saga', 0, 1)}
                        ])
                    },
                    # --- 分支 2: 使用 'lbfgs' 求解器 ---
                    {
                        'solver': 'lbfgs',
                        # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                        'penalty_config': {
                            'penalty': 'l2'
                        }
                    }
                ]),
             'class_weight': hp.choice('cw_logreg_clf_morgan_abc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 (高维稀疏计数) ===
    'Morgan_count': {
         # --- RandomForestClassifier 模型参数 (基线有过拟合) ---\
         "RandomForestClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_rf_clf_morgan_c_abc", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_abc", 100, 5000, 100),
            # 模型参数: 类似 Morgan Binary，但计数特征
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_abc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_abc", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_abc", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_abc", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_abc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_c_abc', ['balanced', None]),
            # scaler: 计数指纹需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线有过拟合) ---\
        "XGBClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_c_abc", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_abc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_abc", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_abc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_abc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_abc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_abc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_abc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_abc", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_abc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.89。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_abc", 1.5, 2.5),
            # scaler: 计数指纹需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_c_abc", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_abc", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_c_abc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_abc", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_abc', ['rbf', 'linear', 'poly']),
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_c_abc', ['balanced', None]),
            # scaler: 计数指纹需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_morgan_c_abc', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostClassifier 模型参数 (基线有过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_c_abc", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_abc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_c_abc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_abc', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_abc', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_abc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_abc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_abc', ['Balanced', 'SqrtBalanced']),
            # scaler: 计数指纹需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_c_abc", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_abc", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_c_abc", np.log(0.001), np.log(1.0)),
            #"max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_abc", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                        # 如果想探索 elasticnet，可以添加下面的结构
                        # {'penalty': 'elasticnet', 'l1_ratio': hp.uniform('l1_ratio_saga', 0, 1)}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_morgan_c_abc', ['balanced', None]),
            # scaler: 计数指纹需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_abc', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 (固定维度 150+) ===
    'MACCS': {
        # --- RandomForestClassifier 模型参数 (基线有过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_abc", 100, 1500, 50),
            # 维度低，但有过拟合。上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_abc", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_abc", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_abc", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_abc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_maccs_abc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线有过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_abc", 100, 2000, 50),
             # 维度低，但有过拟合。上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_abc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_abc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_abc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_abc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_abc", 0.0, 3.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_abc", np.log(1e-4), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_abc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.89。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_abc", 1.5, 2.5),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_abc", np.log(0.001), np.log(1.0)), # C 上限降低
            "gamma": hp.loguniform("gamma_svc_clf_maccs_abc", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_maccs_abc', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_maccs_abc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线有过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_abc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_abc', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_abc', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_abc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_abc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_abc', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_abc", np.log(0.001), np.log(1.0)), # C 上限降低
            #"max_iter": hp.quniform("max_iter_logreg_clf_maccs_abc", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg', [
                 # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                        # 如果想探索 elasticnet，可以添加下面的结构
                        # {'penalty': 'elasticnet', 'l1_ratio': hp.uniform('l1_ratio_saga', 0, 1)}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]), 
             'class_weight': hp.choice('cw_logreg_clf_maccs_abc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    }
}
# ==========================================================================
# 以上是 aero_bio_C_cleaned 数据集的超参数搜索空间

# HYPER_PARAMS_aero_bio_R_cleaned
# 针对数据集: aero_bio_R_cleaned (样本数量: 5334)
# 任务类型: 回归
# 整体策略要点: 大型数据集，基线中等过拟合，整体性能较低。树模型控制过拟合但可探索稍高复杂度；SVR/线性模型需要宽泛探索以改善性能。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_aero_bio_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {
        
        # --- SVR 模型参数 (基线: Train 0.51 -> Test 0.06, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_aer", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_aer", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_aer', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_aer', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_aer', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_aer', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_aer', ['standard', 'minmax', 'maxabs', 'robust'])
        },


        # --- RandomForestRegressor 模型参数 (基线: Train 0.64 -> Test 0.16, 中等过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_aer", 100, 1500, 50), # 树数量上限提高
            "max_depth": hp.quniform("max_depth_rf_reg_desc_aer", 8, 20, 1),     # 中等过拟合/大型数据：上限设为高于常见 GPU 默认 8，允许探索更深树
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_aer", 2, 30, 1), # 下限 >= Default (2)
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_aer", 1, 25, 1),  # 下限 >= Default (1)
            "max_features": hp.choice("max_features_rf_reg_desc_aer", ['sqrt', 'log2', 0.5, 0.7, 1.0]), # 保持探索
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.67 -> Test 0.07, 中等过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_aer", 100, 2000, 50), # 树数量上限提高，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_aer", 4, 12, 1),     # 中等过拟合/大型数据：上限设为高于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_aer", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_aer", 0.6, 1.0), # 通用范围
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_aer", 0.6, 1.0), # 通用范围
            'gamma': hp.uniform("gamma_xgb_reg_desc_aer", 0, 5.0), # 下限 >= Default (0)，探索更大 gamma 增强正则
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_aer", np.log(1e-4), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_aer", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.50 -> Test 0.19, 表现中等，轻微过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_aer', 100, 2000, 50), # 迭代次数上限提高，依赖早停
            'depth': hp.quniform('depth_cat_reg_desc_aer', 4, 10, 1), # 上限设为常见 GPU 默认 8-10
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_aer', np.log(1e-2), np.log(30)), # 对数尺度
            'learning_rate': hp.loguniform('lr_cat_reg_desc_aer', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_aer', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in目标函数
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.30 -> Test -1.64, 表现差) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_aer', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_aer', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.71, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_aer', np.log(1e-7), np.log(1.0)), # 对数尺度，下限设为极小，上限设为默认
            'solver': hp.choice('solver_lasso_reg_desc_aer', ['cd']), # 选择 solver
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_aer', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.34 -> Test -0.15, 中等过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_aer", 100, 1500, 50), # 树数量通用范围
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_aer", 6, 18, 1), # 考虑指纹维度高，上限相对 Descriptors 稍保守
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_aer", 2, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_aer", 1, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_aer", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.53 -> Test -0.18, 中等过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_aer", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_aer", 4, 10, 1), # 明显过拟合/指纹维度高: 上限设为高于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_aer", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_aer", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_aer", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_aer", 0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_aer", np.log(1e-4), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_aer", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.61 -> Test 0.14, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_aer", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_aer", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_aer', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_aer', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_aer', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_aer', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.41 -> Test -0.04, 中等过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_aer', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_aer', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_aer', np.log(1e-2), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_aer', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_aer', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.40 -> Test -1.29, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_aer', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.71, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_aer', np.log(1e-7), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_aer', ['cd']), # 选择 solver
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.35 -> Test -0.03, 中等过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_aer", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_aer", 8, 20, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_aer", 2, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_aer", 1, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_aer", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.53 -> Test -0.03, 中等过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_aer", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_aer", 4, 12, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_aer", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_aer", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_aer", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_aer", 0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_aer", np.log(1e-4), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_aer", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.60 -> Test 0.03, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_aer", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_aer", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_aer', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_aer', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_aer', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_aer', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_aer', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.42 -> Test 0.07, 表现中等，轻微过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_aer', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_aer', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_aer', np.log(1e-2), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_aer', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_aer', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.41 -> Test -3.21, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_aer', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_aer', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.71, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_aer", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_aer", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_aer', np.log(1e-7), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_aer', ['cd']), # 选择 solver   
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_aer', ['standard', 'minmax', 'maxabs', 'robust'])

        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.49 -> Test 0.14, 中等过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_aer", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_aer", 6, 18, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_aer", 2, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_aer", 1, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_aer", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.55 -> Test -0.01, 中等过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_aer", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_aer", 4, 10, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_aer", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_aer", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_aer", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_aer", 0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_aer", np.log(1e-4), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_aer", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.52 -> Test 0.14, 表现差) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_aer", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_aer", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_aer', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_aer', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_maccs_aer', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_aer', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.40 -> Test 0.16, 表现中等，轻微过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_aer', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_aer', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_aer', np.log(1e-2), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_aer', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_aer', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.28 -> Test -0.24, 表现差) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_aer', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.71, 严重欠拟合/无效) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_aer', np.log(1e-7), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_aer', ['cd']), # 选择 solver
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是 aero_bio_R_cleaned 数据集的超参数搜索空间

# HYPER_PARAMS_SI_OH_R_cleaned
# 针对数据集: SI_OH_R_cleaned (样本数量: 1219)
# 任务类型: 回归
# 整体策略要点: 中型数据集，基线严重过拟合。树模型强力控制过拟合；SVR/线性模型放宽正则化探索。策略与 PPARg/IC50 类似。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_SI_OH_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.94 -> Test 0.07, 严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_SIOH", 100, 1000, 50), # 中型数据集，树数量上限适中
            "max_depth": hp.quniform("max_depth_rf_reg_desc_SIOH", 5, 12, 1),     # 严重过拟合/中型数据集: 上限设为低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_SIOH", 5, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_SIOH", 3, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_SIOH", ['sqrt', 'log2', 0.5, 0.7]), # 探索部分特征
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test -0.11, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_SIOH", 100, 1500, 50), # 树数量上限提高，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_SIOH", 3, 8, 1),     # 严重过拟合/中型数据集: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_SIOH", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_SIOH", 0.6, 1.0), # 通用范围
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_SIOH", 0.6, 1.0), # 通用范围
            'gamma': hp.uniform("gamma_xgb_reg_desc_SIOH", 0.1, 5.0), # 过拟合: 下限高于 Default (0)，探索更大 gamma 增强正则
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_SIOH", np.log(1e-3), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_SIOH", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.78 -> Test -0.89, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_SIOH", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_SIOH", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_SIOH', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_SIOH', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_SIOH', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_SIOH', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_SIOH', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.92 -> Test -0.49, 严重过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_SIOH', 100, 1500, 50), # 迭代次数上限适中，依赖早停
            'depth': hp.quniform('depth_cat_reg_desc_SIOH', 4, 8, 1), # 严重过拟合/中型数据集: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_SIOH', np.log(1.0), np.log(30)), # 对数尺度，下限高于 Default (3.0)，探索更强正则化
            'learning_rate': hp.loguniform('lr_cat_reg_desc_SIOH', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_SIOH', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in目标函数
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.80 -> Test -12.38, 表现差) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_SIOH', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_SIOH', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.63, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_SIOH', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_SIOH', ['cd']), # 选择 solver
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_SIOH', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.62 -> Test -0.18, 严重过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_SIOH", 100, 1000, 50), # 树数量上限适中
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_SIOH", 5, 10, 1), # 严重过拟合/指纹维度高/中型数据集: 上限设为远低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_SIOH", 5, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_SIOH", 3, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_morgan_SIOH", ['sqrt', 'log2', 0.5]), # 探索部分特征
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.93 -> Test -0.65, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_SIOH", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_SIOH", 3, 6, 1), # 严重过拟合/指纹维度高: 上限设为默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_SIOH", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_SIOH", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_SIOH", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_SIOH", 0.1, 5.0), # 过拟合: 下限高于 Default (0)
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_SIOH", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_SIOH", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.78 -> Test -0.07, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_SIOH", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_morgan_SIOH", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_SIOH', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_SIOH', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_SIOH', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_SIOH', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.77 -> Test -0.24, 严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_SIOH', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_SIOH', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_SIOH', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_SIOH', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_SIOH', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.87 -> Test -2.65, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_SIOH', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.63, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'solver': hp.choice('solver_lasso_reg_morgan_SIOH', ['cd']), # 选择 solver
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_SIOH', np.log(1e-7), np.log(0.1)),
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.63 -> Test -0.16, 严重过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_SIOH", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_SIOH", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_SIOH", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_SIOH", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_SIOH", ['sqrt', 'log2', 0.5, 0.7]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.95 -> Test -0.34, 严重过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_SIOH", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_SIOH", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_SIOH", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_SIOH", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_SIOH", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_SIOH", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_SIOH", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_SIOH", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.73 -> Test -0.60, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_SIOH", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_SIOH", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_SIOH', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_SIOH', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_SIOH', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_SIOH', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_SIOH', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.79 -> Test -0.81, 严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_SIOH', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_SIOH', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_SIOH', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_SIOH', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_SIOH', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.97 -> Test -154.79, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_SIOH', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_SIOH', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.63, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_SIOH", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_SIOH", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_SIOH', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_SIOH', ['cd']),
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_SIOH', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.82 -> Test 0.18, 严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_SIOH", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_SIOH", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_SIOH", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_SIOH", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_SIOH", ['sqrt', 'log2', 0.5, 0.7]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.96 -> Test 0.019, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_SIOH", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_SIOH", 3, 6, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_SIOH", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_SIOH", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_SIOH", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_SIOH", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_SIOH", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_SIOH", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.77 -> Test 0.08, 表现差) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_SIOH", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_SIOH", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_SIOH', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_SIOH', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_maccs_SIOH', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_SIOH', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.81 -> Test 0.13, 严重过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_SIOH', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_SIOH', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_SIOH', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_SIOH', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_SIOH', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.65 -> Test -0.74, 表现差) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_SIOH', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.63, 严重欠拟合/无效) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_SIOH', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_maccs_SIOH', ['cd']),
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是 SI_OH_R_cleaned 数据集的超参数搜索空间
# HYPER_PARAMS_SI_SO4_R_cleaned
# 针对数据集: SI_SO4_R_cleaned (样本数量: 388)
# 任务类型: 回归
# 整体策略要点: 小型数据集，基线非常严重过拟合。树模型最强力控制过拟合；SVR/线性模型放宽正则化探索。策略与 pkd/fubrain 类似，最严格。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_SI_SO4_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.93 -> Test 0.33, 非常严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_SI_SO4", 50, 400, 25), # 树数量上限降低
            "max_depth": hp.quniform("max_depth_rf_reg_desc_SI_SO4", 3, 7, 1),     # 非常严重过拟合/小型数据集: 上限设为极低
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_SI_SO4", 15, 50, 1), # 显著提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_SI_SO4", 10, 40, 1),  # 显著提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_SI_SO4", ['sqrt', 0.3]), # 探索更少特征
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test -0.34, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_SI_SO4", 50, 800, 50), # 树数量上限降低
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_SI_SO4", 2, 4, 1),     # 非常严重过拟合/小型数据集: 上限设为极低
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_SI_SO4", np.log(0.01), np.log(0.3)), # 对数尺度，稍微提高下限
            'subsample': hp.uniform("subsample_xgb_reg_desc_SI_SO4", 0.8, 1.0), # 提高下限
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_SI_SO4", 0.8, 1.0), # 提高下限
            'gamma': hp.uniform("gamma_xgb_reg_desc_SI_SO4", 1.0, 5.0), # 过拟合: 下限显著高于 Default (0)
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_SI_SO4", np.log(1e-1), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_SI_SO4", np.log(1), np.log(20)),
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.79 -> Test -0.15, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_SI_SO4", np.log(0.001), np.log(1000)), # 表现差/小型数据集: C 上限保守
            "gamma": hp.loguniform("gamma_svr_reg_desc_SI_SO4", np.log(1e-5), np.log(0.5)), # Gamma 上限保守
            'epsilon': hp.uniform('epsilon_svr_reg_desc_SI_SO4', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_SI_SO4', ['rbf', 'linear']), # 中小型数据集，可能线性核更鲁棒
            'degree': hp.quniform('degree_svr_reg_desc_SI_SO4', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_SI_SO4', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_SI_SO4', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.97 -> Test 0.48, 非常严重过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_SI_SO4', 50, 800, 50),
            'depth': hp.quniform('depth_cat_reg_desc_SI_SO4', 2, 5, 1), # 非常严重过拟合/小型数据集: 上限设为极低
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_SI_SO4', np.log(10.0), np.log(50)), # 对数尺度，显著高于 Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_desc_SI_SO4', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_SI_SO4', 0.5, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.93 -> Test -70.77, 表现差) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_SI_SO4', np.log(1e-5), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_SI_SO4', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.40, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_SI_SO4', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_SI_SO4', ['cd']),
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_SI_SO4', ['standard', 'minmax', 'maxabs', 'robust']),
            'max_iter': hp.quniform('max_iter_lasso_reg_desc_SI_SO4', 5000, 30000, 1000), # Lasso 迭代次数
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.78 -> Test 0.47, 非常严重过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_SI_SO4", 50, 400, 25), # 树数量上限降低
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_SI_SO4", 4, 9, 1), # 非常严重过拟合/指纹维度高/小型数据集: 上限设为远低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_SI_SO4", 15, 50, 1), # 显著提高下限
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_SI_SO4", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_SI_SO4", ['sqrt', 0.3]),
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.98 -> Test 0.33, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_SI_SO4", 50, 800, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_SI_SO4", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_SI_SO4", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_SI_SO4", 0.7, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_SI_SO4", 0.7, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_SI_SO4", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_SI_SO4", np.log(1e-2), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_SI_SO4", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.77 -> Test 0.23, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_SI_SO4", np.log(0.001), np.log(1000)), # 表现差/小型数据集: C 上限保守
            "gamma": hp.loguniform("gamma_svr_reg_morgan_SI_SO4", np.log(1e-6), np.log(0.5)), # Gamma 上限保守
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_SI_SO4', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_SI_SO4', ['rbf', 'linear']),
            'degree': hp.quniform('degree_svr_reg_morgan_SI_SO4', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_SI_SO4', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.87 -> Test 0.34, 非常严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_SI_SO4', 50, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_SI_SO4', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_SI_SO4', np.log(5.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_SI_SO4', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_SI_SO4', 0.5, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.96 -> Test -0.86, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_SI_SO4', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.40, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_SI_SO4', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_morgan_SI_SO4', ['cd']),
            'max_iter': hp.quniform('max_iter_lasso_reg_morgan_SI_SO4', 5000, 30000, 1000), # Lasso 迭代次数
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.78 -> Test 0.41, 非常严重过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_SI_SO4", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_SI_SO4", 6, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_SI_SO4", 3, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_SI_SO4", 2, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_SI_SO4", ['sqrt', 'log2', 0.5, 0.7]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.03, 非常严重过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_SI_SO4", 50, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_SI_SO4", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_SI_SO4", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_SI_SO4", 0.7, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_SI_SO4", 0.7, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_SI_SO4", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_SI_SO4", np.log(1e-2), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_SI_SO4", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.73 -> Test -0.18, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_SI_SO4", np.log(0.001), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_SI_SO4", np.log(1e-6), np.log(0.5)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_SI_SO4', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_SI_SO4', ['rbf', 'linear']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_SI_SO4', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_SI_SO4', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_SI_SO4', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.88 -> Test 0.34, 非常严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_SI_SO4', 50, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_SI_SO4', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_SI_SO4', np.log(5.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_SI_SO4', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_SI_SO4', 0.5, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.98 -> Test -4.63, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_SI_SO4', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_SI_SO4', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.40, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_SI_SO4", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_SI_SO4", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_SI_SO4', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_SI_SO4', ['cd']),
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_SI_SO4', ['standard', 'minmax', 'maxabs', 'robust']),
            'max_iter': hp.quniform('max_iter_lasso_reg_morgan_c_SI_SO4', 5000, 30000, 1000), # Lasso 迭代次数
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.81 -> Test 0.36, 严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_SI_SO4", 50, 400, 25),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_SI_SO4", 4, 9, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_SI_SO4", 15, 50, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_SI_SO4", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_SI_SO4", ['sqrt', 0.3]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.96 -> Test -0.55, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_SI_SO4", 50, 800, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_SI_SO4", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_SI_SO4", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_SI_SO4", 0.8, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_SI_SO4", 0.8, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_SI_SO4", 1.0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_SI_SO4", np.log(1e-1), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_SI_SO4", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.78 -> Test 0.26, 表现差) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_SI_SO4", np.log(0.001), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_SI_SO4", np.log(1e-6), np.log(0.5)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_SI_SO4', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_SI_SO4', ['rbf', 'linear']),
            'degree': hp.quniform('degree_svr_reg_maccs_SI_SO4', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_SI_SO4', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.81 -> Test 0.27, 严重过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_SI_SO4', 50, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_SI_SO4', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_SI_SO4', np.log(5.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_SI_SO4', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_SI_SO4', 0.5, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.80 -> Test -2.80, 表现差) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_SI_SO4', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.40, 严重欠拟合/无效) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_SI_SO4', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_maccs_SI_SO4', ['cd']),
            'max_iter': hp.quniform('max_iter_lasso_reg_maccs_SI_SO4', 5000, 30000, 1000), # Lasso 迭代次数
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是 SI_SO4_R_cleaned 数据集的超参数搜索空间

# P-dataset

# HYPER_PARAMS_solubility_R_cleaned
# 针对数据集: solubility_R_cleaned (样本数量: 1386)
# 任务类型: 回归
# 整体策略要点: 中型数据集，基线中等过拟合，整体性能良好。树模型控制过拟合；SVR/线性模型较宽泛探索。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_solubility_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.99 -> Test 0.58, 显著过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_sol", 100, 1200, 50), # 树数量上限适中
            "max_depth": hp.quniform("max_depth_rf_reg_desc_sol", 6, 14, 1),     # 显著过拟合/中型数据集: 上限设为低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_sol", 3, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_sol", 2, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_sol", ['sqrt', 'log2', 0.5, 0.7]), # 探索部分特征
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.63, 显著过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_sol", 100, 1500, 50), # 树数量上限提高，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_sol", 4, 9, 1),     # 显著过拟合/中型数据集: 上限设为高于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_sol", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_sol", 0.6, 1.0), # 通用范围
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_sol", 0.6, 1.0), # 通用范围
            'gamma': hp.uniform("gamma_xgb_reg_desc_sol", 0.1, 5.0), # 过拟合: 下限高于 Default (0)，探索更大 gamma 增强正则
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_sol", np.log(1e-3), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_sol", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.95 -> Test 0.42, 较好表现) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_sol", np.log(0.001), np.log(10000)), # 较好表现: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_sol", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_sol', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_sol', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_sol', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_sol', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_sol', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.98 -> Test 0.69, 较好表现, 轻微过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_sol', 100, 1500, 50), # 迭代次数上限适中，依赖早停
            'depth': hp.quniform('depth_cat_reg_desc_sol', 4, 10, 1), # 轻微过拟合/中型数据集: 上限设为常见 GPU 默认 8-10
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_sol', np.log(1.0), np.log(30)), # 对数尺度，下限高于 Default (3.0)，探索更强正则化
            'learning_rate': hp.loguniform('lr_cat_reg_desc_sol', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_sol', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in目标函数
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.96 -> Test 0.10, 表现差) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_sol', np.log(1e-5), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_sol', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.63 -> Test 0.58, 表现尚可) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_sol', np.log(1e-7), np.log(1.0)), # 表现尚可: 探索极小 alpha，上限设为 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_sol', ['cd','qn']), # 提高迭代次数上限
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_sol', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.80 -> Test 0.30, 显著过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_sol", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_sol", 6, 14, 1), # 显著过拟合/指纹维度高/中型数据集: 上限设为低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_sol", 3, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_sol", 2, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_morgan_sol", ['sqrt', 'log2', 0.5, 0.7]), # 探索部分特征
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.96 -> Test 0.02, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_sol", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_sol", 3, 6, 1), # 严重过拟合/指纹维度高: 上限设为默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_sol", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_sol", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_sol", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_sol", 0.1, 5.0), # 过拟合: 下限高于 Default (0)
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_sol", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_sol", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.88 -> Test 0.30, 尚可表现) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_sol", np.log(0.001), np.log(10000)), # 较好表现: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_morgan_sol", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_sol', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_sol', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_morgan_sol', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_sol', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.89 -> Test 0.17, 显著过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_sol', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_sol', 4, 8, 1), # 显著过拟合: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_sol', np.log(1.0), np.log(30)), # 对数尺度，下限高于 Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_sol', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_sol', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.94 -> Test -1.19, 表现差) ---
        # Default: alpha=1.0
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_sol', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test 0.00, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_sol', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_morgan_sol', ['cd']),
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.83 -> Test 0.46, 显著过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_sol", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_sol", 6, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_sol", 3, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_sol", 2, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_sol", ['sqrt', 'log2', 0.5, 0.7]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.75, 显著过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_sol", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_sol", 4, 9, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_sol", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_sol", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_sol", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_sol", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_sol", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_sol", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.87 -> Test 0.15, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_sol", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_sol", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_sol', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_sol', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_sol', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_sol', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_sol', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.94 -> Test 0.75, 较好表现, 轻微过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_sol', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_sol', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_sol', np.log(1e-2), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_sol', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_sol', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.99 -> Test -2.20, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_sol', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_sol', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.32 -> Test 0.12, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_sol", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_sol", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_sol', np.log(1e-7), np.log(1.0)), # 对数尺度，下限极小，上限设为默认
            'solver': hp.choice('solver_lasso_reg_morgan_c_sol', ['cd']),
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_sol', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.90 -> Test 0.53, 显著过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_sol", 100, 1200, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_sol", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_sol", 3, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_sol", 2, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_sol", ['sqrt', 'log2', 0.5, 0.7]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.94 -> Test 0.40, 显著过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_sol", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_sol", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_sol", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_sol", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_sol", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_sol", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_sol", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_sol", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.87 -> Test 0.60, 较好表现) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_sol", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_sol", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_sol', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_sol', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_maccs_sol', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_sol', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.89 -> Test 0.53, 较好表现, 轻微过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_sol', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_sol', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_sol', np.log(1e-2), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_sol', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_sol', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.81 -> Test -0.48, 表现差) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_sol', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
            # 'solver': hp.choice('solver_ridge_reg_maccs_sol', ['svd', 'lsqr', 'sparse_cg']),
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test 0.00, 严重欠拟合/无效) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_sol', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_maccs_sol', ['cd']),
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是 solubility_R_cleaned 数据集的超参数搜索空间

# HYPER_PARAMS_MH_1425_R_cleaned
# 针对数据集: MH_1425_R_cleaned (样本数量: 1075)
# 任务类型: 回归
# 整体策略要点: 中型数据集，树模型非常严重过拟合，线性模型波动大但有高潜力。树模型强力控制过拟合；SVR/线性模型宽泛探索。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_MH_1425_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.99 -> Test 0.89, 非常严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_MH1425", 100, 1000, 50), # 树数量上限适中
            "max_depth": hp.quniform("max_depth_rf_reg_desc_MH1425", 5, 12, 1),     # 非常严重过拟合/中型数据集: 上限设为低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_MH1425", 5, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_MH1425", 3, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_MH1425", ['sqrt', 'log2', 0.5, 0.7]), # 探索部分特征
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.94, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_MH1425", 100, 1500, 50), # 树数量上限提高，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_MH1425", 3, 8, 1),     # 非常严重过拟合/中型数据集: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_MH1425", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_MH1425", 0.6, 1.0), # 通用范围
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_MH1425", 0.6, 1.0), # 通用范围
            'gamma': hp.uniform("gamma_xgb_reg_desc_MH1425", 0.1, 5.0), # 过拟合: 下限高于 Default (0)，探索更大 gamma 增强正则
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_MH1425", np.log(1e-3), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_MH1425", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.47 -> Test 0.30, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_MH1425", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_MH1425", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_MH1425', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_MH1425', ['rbf', 'linear', 'poly','sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_MH1425', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_MH1425', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_MH1425', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.98 -> Test 0.94, 非常严重过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_MH1425', 100, 1500, 50), # 迭代次数上限适中，依赖早停
            'depth': hp.quniform('depth_cat_reg_desc_MH1425', 4, 8, 1), # 非常严重过拟合/中型数据集: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_MH1425', np.log(1.0), np.log(30)), # 对数尺度，下限高于 Default (3.0)，探索更强正则化
            'learning_rate': hp.loguniform('lr_cat_reg_desc_MH1425', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_MH1425', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in目标函数
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.99 -> Test 0.94, 表现好) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_MH1425', np.log(1e-6), np.log(10000)), # 表现好: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_MH1425', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.97 -> Test 0.96, 表现好) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_MH1425', np.log(1e-7), np.log(1.0)), # 表现好: 探索极小 alpha，上限设为 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_MH1425', ['cd','qn']), # 提高迭代次数上限
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_MH1425', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.85 -> Test 0.22, 非常严重过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_MH1425", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_MH1425", 5, 10, 1), # 非常严重过拟合/指纹维度高/中型数据集: 上限设为远低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_MH1425", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_MH1425", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_MH1425", ['sqrt', 'log2', 0.5]), # 探索部分特征
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.30, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_MH1425", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_MH1425", 3, 6, 1), # 严重过拟合/指纹维度高: 上限设为默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_MH1425", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_MH1425", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_MH1425", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_MH1425", 0.1, 5.0), # 过拟合: 下限高于 Default (0)
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_MH1425", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_MH1425", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.33 -> Test 0.14, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_MH1425", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_morgan_MH1425", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_MH1425', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_MH1425', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_morgan_MH1425', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_MH1425', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.89 -> Test 0.34, 非常严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_MH1425', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_MH1425', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_MH1425', np.log(1.0), np.log(30)), # 下限高于 Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_MH1425', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_MH1425', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.97 -> Test 0.38, 表现好) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_MH1425', np.log(1e-6), np.log(10000)), # 表现好: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.53 -> Test 0.18, 表现差/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_MH1425', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_morgan_MH1425', ['cd']),
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.89 -> Test 0.47, 非常严重过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_MH1425", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_MH1425", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_MH1425", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_MH1425", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_MH1425", ['sqrt', 'log2', 0.5, 0.7]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.79, 非常严重过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_MH1425", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_MH1425", 4, 9, 1), # 非常严重过拟合: 上限设为高于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_MH1425", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_MH1425", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_MH1425", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_MH1425", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_MH1425", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_MH1425", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.34 -> Test 0.24, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_MH1425", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_MH1425", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_MH1425', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_MH1425', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_MH1425', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_MH1425', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_MH1425', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.96 -> Test 0.80, 非常严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_MH1425', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_MH1425', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_MH1425', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_MH1425', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_MH1425', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.99 -> Test 0.83, 表现好) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_MH1425', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_MH1425', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.93 -> Test 0.88, 表现好) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_MH1425", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_MH1425", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_MH1425', np.log(1e-7), np.log(1.0)), # 探索极小 alpha，上限默认
            'solver': hp.choice('solver_lasso_reg_morgan_c_MH1425', ['cd','qn']),
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_MH1425', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.95 -> Test 0.40, 非常严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_MH1425", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_MH1425", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_MH1425", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_MH1425", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_MH1425", ['sqrt', 'log2', 0.5, 0.7]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.98 -> Test 0.53, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_MH1425", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_MH1425", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_MH1425", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_MH1425", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_MH1425", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_MH1425", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_MH1425", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_MH1425", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.37 -> Test 0.18, 表现差) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_MH1425", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_MH1425", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_MH1425', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_MH1425', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_maccs_MH1425', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_MH1425', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.93 -> Test 0.50, 严重过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_MH1425', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_MH1425', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_MH1425', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_MH1425', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_MH1425', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.77 -> Test 0.42, 表现一般) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_MH1425', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.60 -> Test 0.39, 表现差) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_MH1425', np.log(1e-7), np.log(1.0)), # 探索极小 alpha，上限设为默认
            'solver': hp.choice('solver_lasso_reg_maccs_MH1425', ['cd']),
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是 MH_1425_R_cleaned 数据集的超参数搜索空间

# HYPER_PARAMS_koc_R_cleaned
# 针对数据集: koc_R_cleaned (样本数量: 751)
# 任务类型: 回归
# 整体策略要点: 中型数据集，基线严重过拟合。树模型强力控制过拟合；SVR/线性模型宽泛探索。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_koc_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.97 -> Test 0.72, 严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_koc", 100, 1000, 50), # 树数量上限适中
            "max_depth": hp.quniform("max_depth_rf_reg_desc_koc", 6, 14, 1),     # 严重过拟合/中型数据集: 上限设为低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_koc", 3, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_koc", 2, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_koc", ['sqrt', 'log2', 0.5, 0.7]), # 探索部分特征
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.77, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_koc", 100, 1500, 50), # 树数量上限提高，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_koc", 4, 9, 1),     # 严重过拟合/中型数据集: 上限设为高于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_koc", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_koc", 0.6, 1.0), # 通用范围
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_koc", 0.6, 1.0), # 通用范围
            'gamma': hp.uniform("gamma_xgb_reg_desc_koc", 0.1, 5.0), # 过拟合: 下限高于 Default (0)，探索更大 gamma 增强正则
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_koc", np.log(1e-3), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_koc", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.93 -> Test 0.42, 表现中等) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_koc", np.log(0.001), np.log(10000)), # 表现中等: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_koc", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_koc', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_koc', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_koc', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_koc', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_koc', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.96 -> Test 0.77, 显著过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_koc', 100, 1500, 50), # 迭代次数上限适中，依赖早停
            'depth': hp.quniform('depth_cat_reg_desc_koc', 4, 10, 1), # 显著过拟合/中型数据集: 上限设为常见 GPU 默认 8-10
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_koc', np.log(1.0), np.log(30)), # 对数尺度，下限高于 Default (3.0)，探索更强正则化
            'learning_rate': hp.loguniform('lr_cat_reg_desc_koc', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_koc', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in目标函数
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.94 -> Test 0.46, 表现一般) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_koc', np.log(1e-5), np.log(10000)), # 表现一般: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_koc', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.28, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_koc', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_koc', ['cd']), # 提高迭代次数上限
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_koc', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.79 -> Test 0.28, 显著过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_koc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_koc", 6, 14, 1), # 显著过拟合/指纹维度高/中型数据集: 上限设为低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_koc", 3, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_koc", 2, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_morgan_koc", ['sqrt', 'log2', 0.5, 0.7]), # 探索部分特征
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.98 -> Test 0.46, 显著过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_koc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_koc", 4, 9, 1), # 显著过拟合/指纹维度高: 上限设为高于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_koc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_koc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_koc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_koc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_koc", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_koc", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.87 -> Test 0.39, 表现尚可) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_koc", np.log(0.001), np.log(10000)), # 较好表现: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_morgan_koc", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_koc', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_koc', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_koc', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_koc', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.88 -> Test 0.31, 显著过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_koc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_koc', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_koc', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_koc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_koc', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.96 -> Test 0.20, 表现一般) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_koc', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.28, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_koc', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_morgan_koc', ['cd']),
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.84 -> Test 0.41, 显著过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_koc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_koc", 6, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_koc", 3, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_koc", 2, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_koc", ['sqrt', 'log2', 0.5, 0.7]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.53, 严重过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_koc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_koc", 4, 9, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_koc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_koc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_koc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_koc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_koc", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_koc", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.88 -> Test 0.12, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_koc", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_koc", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_koc', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_koc', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_koc', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_koc', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_koc', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.91 -> Test 0.51, 显著过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_koc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_koc', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_koc', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_koc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_koc', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.99 -> Test 0.02, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_koc', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_koc', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.28, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_koc", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_koc", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_koc', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_koc', ['cd']),
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_koc', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.87 -> Test 0.43, 显著过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_koc", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_koc", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_koc", 3, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_koc", 2, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_koc", ['sqrt', 'log2', 0.5, 0.7]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.94 -> Test 0.45, 显著过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_koc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_koc", 4, 9, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_koc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_koc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_koc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_koc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_koc", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_koc", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.83 -> Test 0.34, 表现中等) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_koc", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_koc", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_koc', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_koc', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_maccs_koc', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_koc', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.85 -> Test 0.52, 显著过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_koc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_koc', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_koc', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_koc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_koc', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.77 -> Test 0.28, 表现一般) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_koc', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.28, 严重欠拟合/无效) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_koc', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_maccs_koc', ['cd']),
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是 koc_R_cleaned 数据集的超参数搜索空间

# HYPER_PARAMS_MNa_720_R_cleaned
# 针对数据集: MNa_720_R_cleaned (样本数量: 645)
# 任务类型: 回归
# 整体策略要点: 中型数据集，树模型非常严重过拟合，线性模型波动大但有高潜力。树模型强力控制过拟合；SVR/线性模型宽泛探索。策略与 MH_1425 类似。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_MNa_720_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.98 -> Test 0.86, 非常严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_MNa720", 100, 1000, 50), # 树数量上限适中
            "max_depth": hp.quniform("max_depth_rf_reg_desc_MNa720", 5, 12, 1),     # 非常严重过拟合/中型数据集: 上限设为低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_MNa720", 5, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_MNa720", 3, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_MNa720", ['sqrt', 'log2', 0.5, 0.7]), # 探索部分特征
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.91, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_MNa720", 100, 1500, 50), # 树数量上限提高，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_MNa720", 3, 8, 1),     # 非常严重过拟合/中型数据集: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_MNa720", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_MNa720", 0.6, 1.0), # 通用范围
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_MNa720", 0.6, 1.0), # 通用范围
            'gamma': hp.uniform("gamma_xgb_reg_desc_MNa720", 0.1, 5.0), # 过拟合: 下限高于 Default (0)，探索更大 gamma 增强正则
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_MNa720", np.log(1e-3), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_MNa720", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.38 -> Test 0.07, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_MNa720", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_MNa720", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_MNa720', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_MNa720', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_MNa720', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_MNa720', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_MNa720', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.98 -> Test 0.88, 非常严重过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_MNa720', 100, 1500, 50), # 迭代次数上限适中，依赖早停
            'depth': hp.quniform('depth_cat_reg_desc_MNa720', 4, 8, 1), # 非常严重过拟合/中型数据集: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_MNa720', np.log(1.0), np.log(30)), # 对数尺度，下限高于 Default (3.0)，探索更强正则化
            'learning_rate': hp.loguniform('lr_cat_reg_desc_MNa720', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_MNa720', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in目标函数
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.99 -> Test 0.91, 表现好) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_MNa720', np.log(1e-6), np.log(10000)), # 表现好: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_MNa720', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.94 -> Test 0.92, 表现好) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_MNa720', np.log(1e-7), np.log(1.0)), # 表现好: 探索极小 alpha，上限设为 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_MNa720', ['cd','qn']), # 提高迭代次数上限
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_MNa720', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.83 -> Test 0.18, 非常严重过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_MNa720", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_MNa720", 5, 10, 1), # 非常严重过拟合/指纹维度高/中型数据集: 上限设为远低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_MNa720", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_MNa720", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_MNa720", ['sqrt', 'log2', 0.5]),
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.30, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_MNa720", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_MNa720", 3, 6, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_MNa720", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_MNa720", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_MNa720", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_MNa720", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_MNa720", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_MNa720", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.18 -> Test -0.09, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_MNa720", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_MNa720", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_MNa720', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_MNa720', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_MNa720', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_MNa720', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.89 -> Test 0.31, 非常严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_MNa720', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_MNa720', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_MNa720', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_MNa720', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_MNa720', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.98 -> Test -0.07, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_MNa720', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.38 -> Test 0.009, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_MNa720', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_morgan_MNa720', ['cd']),
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.87 -> Test 0.53, 非常严重过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_MNa720", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_MNa720", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_MNa720", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_MNa720", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_MNa720", ['sqrt', 'log2', 0.5, 0.7]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.74, 严重过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_MNa720", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_MNa720", 4, 9, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_MNa720", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_MNa720", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_MNa720", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_MNa720", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_MNa720", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_MNa720", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.15 -> Test 0.008, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_MNa720", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_MNa720", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_MNa720', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_MNa720', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_MNa720', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_MNa720', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_MNa720', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.96 -> Test 0.76, 严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_MNa720', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_MNa720', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_MNa720', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_MNa720', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_MNa720', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.99 -> Test 0.82, 表现好) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_MNa720', np.log(1e-6), np.log(10000)), # 表现好: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_MNa720', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.92 -> Test 0.87, 表现好) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_MNa720", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_MNa720", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_MNa720', np.log(1e-7), np.log(1.0)), # 探索极小 alpha，上限默认
            'solver': hp.choice('solver_lasso_reg_morgan_c_MNa720', ['cd','qn']),
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_MNa720', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.91 -> Test 0.33, 非常严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_MNa720", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_MNa720", 5, 12, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_MNa720", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_MNa720", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_MNa720", ['sqrt', 'log2', 0.5, 0.7]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.98 -> Test 0.51, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_MNa720", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_MNa720", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_MNa720", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_MNa720", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_MNa720", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_MNa720", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_MNa720", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_MNa720", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.19 -> Test -0.03, 表现差) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_MNa720", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_MNa720", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_MNa720', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_MNa720', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_maccs_MNa720', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_MNa720', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.92 -> Test 0.55, 严重过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_MNa720', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_MNa720', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_MNa720', np.log(1.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_MNa720', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_MNa720', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.68 -> Test 0.28, 表现一般) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_MNa720', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.44 -> Test 0.24, 表现差) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_MNa720', np.log(1e-7), np.log(1.0)),
            'solver': hp.choice('solver_lasso_reg_maccs_MNa720', ['cd']),
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是 MNa_720_R_cleaned 数据集的超参数搜索空间

# T-dataset

# ==========================================================================
# Version A: 二分类问题超参数搜索空间
# 针对数据集: TSHR_agonist_activity_C_cleaned
# 样本数量: 8669 (大型数据集)
# 类别不平衡比例: 负样本 : 正样本 ≈ 2.64 : 1 (中等不平衡)
# 基线表现: 普遍非常严重的过拟合，不加权时 Recall/F1 偏低。
#
# 策略: 大型数据集+严重过拟合 -> 中等严格的过拟合控制边界 + 重点探索类别加权
# ==========================================================================

HYPER_PARAMS_TSHR_agonist_activity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合, Default max_depth=16, min_samples_leaf=1) ---\
        "RandomForestClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_tshr", 100, 1500, 50),
            # 深度: 默认 16。严重过拟合，中等严格控制，上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_tshr", 5, 14, 1), # 相比默认上限降低
            # 分裂所需样本数: 默认 2。提高下限以抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_tshr", 5, 30, 1), # 相比默认下限提高
            # 叶节点所需样本数: 默认 1。提高下限以抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_tshr", 3, 25, 1),  # 相比默认下限提高
            # 特征采样: 探索不同比例，sqrt 是默认起点
            "max_features": hp.choice("max_features_rf_clf_desc_tshr", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_rf_clf_desc_tshr', ['balanced', None]),
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合, Default max_depth=6, gamma=0, reg_alpha=0) ---\
        "XGBClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_tshr", 100, 2000, 50),
            # 深度: 默认 6。非常严重过拟合，中等严格控制，上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_tshr", 3, 8, 1), # 上限设为 8 (常见 GPU 默认值)
            # 学习率: 宽泛对数范围，探索步长
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_tshr", np.log(0.005), np.log(0.3)),
            # 子采样: 探索不同比例，控制过拟合
            'subsample': hp.uniform("subsample_xgb_clf_desc_tshr", 0.5, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_tshr", 0.5, 1.0),
            # gamma: 默认 0。提高下限以增强正则化，探索更大的 gamma 值。
            'gamma': hp.uniform("gamma_xgb_clf_desc_tshr", 0.1, 5.0),
            # 正则化 (alpha/lambda): 默认 0/1。对数尺度探索更强正则化，下限高于默认。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_tshr", np.log(1e-3), np.log(10)), # 下限设为 1e-3
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_tshr", np.log(1.0), np.log(10)), # 下限设为 1.0
            # scale_pos_weight: 数据集不平衡 (2.64:1)。重点探索类别加权，范围围绕 2.64。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_tshr", 2.0, 3.5),
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- SVC 模型参数 (基线严重过拟合, Default C=1.0, gamma='scale') ---\
        "SVC": {
            # C: 默认 1.0。严重过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_svc_clf_desc_tshr", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # gamma: 默认 'scale'。探索对数尺度范围，上限降低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_tshr", np.log(1e-6), np.log(0.5)), # 上限设为 0.5
            # kernel: 探索不同核函数
            'kernel': hp.choice('kernel_svc_clf_desc_tshr', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_svc_clf_desc_tshr', ['balanced', None]),
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_tshr', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 probability=True, random_state 在目标函数中
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, Default depth=6/8/16, l2_leaf_reg=3.0) ---\
        "CatBoostClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_tshr', 100, 1500, 50),
            # 深度: 默认 6/8。严重过拟合，中等严格控制，上限设为中等。
            'depth': hp.quniform('depth_cat_clf_desc_tshr', 4, 8, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化，下限高于默认。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_tshr', np.log(3.0), np.log(30)), # 下限设为 3.0
            # 学习率: 宽泛对数范围
            'learning_rate': hp.loguniform('lr_cat_clf_desc_tshr', np.log(0.005), np.log(0.2)),
             # Bagging temperature: 探索不同值
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_tshr', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项探索类别加权。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_tshr', ['Balanced', 'SqrtBalanced']),
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合, Default C=1.0, max_iter=100) ---\
        "LogisticRegression": {
            # C: 默认 1.0。严重过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_logreg_clf_desc_tshr", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # max_iter: 默认 100 (非常低)。必须设置高上限以保证收敛。
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_tshr", 10000, 30000, 1000), # 提高上限
             # class_weight: cuML LogReg 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
             'class_weight': hp.choice('cw_logreg_clf_desc_tshr', ['balanced', None]),
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_tshr', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 penalty='l2', solver='qn' 等在目标函数中
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 (高维稀疏) ===
    'Morgan': {
         # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
         "RandomForestClassifier": {
            # 指纹参数: 固定范围 (按你的要求)
            "radius": hp.quniform("radius_rf_clf_morgan_tshr", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_tshr", 100, 5000, 100),
            # 模型参数: 类似描述符，但可能需要更严格的过拟合控制 (高维稀疏性)
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_tshr", 100, 1500, 50),
            # 深度: 相比描述符上限更低以应对高维过拟合
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_tshr", 4, 12, 1),
            # 分裂/叶节点样本数: 相比描述符下限更高以应对高维稀疏性
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_tshr", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_tshr", 5, 30, 1),
            # 特征采样: 探索更小的特征比例
            "max_features": hp.choice("max_features_rf_clf_morgan_tshr", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_tshr', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
         },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
            # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_tshr", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_tshr", 100, 5000, 100),
            # 模型参数: 类似描述符，但更严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_tshr", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_tshr", 2, 6, 1), # 上限低
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_tshr", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_tshr", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_tshr", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_tshr", 0.2, 5.0), # 下限高
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_tshr", np.log(1e-2), np.log(10)), # 下限高
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_tshr", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 2.64。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_tshr", 2.0, 3.5),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线严重过拟合, 表现相对较好) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_tshr", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_tshr", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_tshr", np.log(0.001), np.log(1.0)),
            # gamma 对二元高维特征可能需要非常小的值，探索宽范围。
            "gamma": hp.loguniform("gamma_svc_clf_morgan_tshr", np.log(1e-7), np.log(0.1)), # gamma 对二元高维特征可能需要非常小的值
            'kernel': hp.choice('kernel_svc_clf_morgan_tshr', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_tshr', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, 表现相对较好) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_tshr", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_tshr", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_tshr', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_tshr', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_tshr', np.log(2.0), np.log(30)), # 下限高
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_tshr', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_tshr', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_tshr', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_tshr", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_tshr", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_tshr", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_tshr", 10000, 30000, 1000),
             'solver_config': hp.choice('solver_config_logreg_morgan_tshr', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_morgan_tshr', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_tshr', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 (高维稀疏计数) ===
    'Morgan_count': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_rf_clf_morgan_c_tshr", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_tshr", 100, 5000, 100),
            # 模型参数: 类似 Morgan Binary，但计数特征
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_tshr", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_tshr", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_tshr", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_tshr", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_tshr", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_c_tshr', ['balanced', None]),
            # scaler: 计数指纹需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_c_tshr", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_tshr", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_tshr", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_tshr", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_tshr", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_tshr", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_tshr", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_tshr", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_tshr", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_tshr", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 2.64。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_tshr", 2.0, 3.5),
            # scaler: 计数指纹需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线严重过拟合, 表现相对较好) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_c_tshr", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_tshr", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_c_tshr", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_tshr", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_tshr', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项。只支持多分类
            'class_weight': hp.choice('cw_svc_clf_morgan_c_tshr', ['balanced', None]),
            # scaler: 计数指纹需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_morgan_c_tshr', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, 表现相对较好) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_c_tshr", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_tshr", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_c_tshr', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_tshr', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_tshr', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_tshr', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_tshr', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_tshr', ['Balanced', 'SqrtBalanced']),
            # scaler: 计数指纹需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_c_tshr", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_tshr", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_c_tshr", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_tshr", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_tshr', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_morgan_c_tshr', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_tshr', ['balanced', None]),
            # scaler: 计数指纹需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_tshr', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === MACCS Keys ('MACCS') 特征 (固定维度 150+) ===
    'MACCS': {
        # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_tshr", 100, 1500, 50),
            # 维度低，但过拟合严重。上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_tshr", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_tshr", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_tshr", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_tshr", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_maccs_tshr', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_tshr", 100, 2000, 50),
             # 维度低，但过拟合严重。上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_tshr", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_tshr", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_tshr", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_tshr", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_tshr", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_tshr", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_tshr", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 2.64。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_tshr", 2.0, 3.5),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_tshr", np.log(0.001), np.log(1.0)), # C 上限降低
            "gamma": hp.loguniform("gamma_svc_clf_maccs_tshr", np.log(1e-6), np.log(0.1)), # gamma 对二元特征可能需要非常小的值
            'kernel': hp.choice('kernel_svc_clf_maccs_tshr', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_maccs_tshr', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_tshr', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_tshr', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_tshr', np.log(2.0), np.log(30)), # 下限高
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_tshr', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_tshr', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_tshr', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_tshr", np.log(0.001), np.log(1.0)), # C 上限降低
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_tshr", 10000, 30000, 1000), # 高上限
            'solver_config': hp.choice('solver_config_logreg_maccs_tshr', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_maccs_tshr', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_tshr', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    }
}
# ==========================================================================
# 以上是 TSHR_agonist_activity_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version A: 二分类问题超参数搜索空间
# 针对数据集: hepatoxicity_C_cleaned
# 样本数量: 3786 (大型数据集)
# 类别不平衡比例: 负样本 : 正样本 ≈ 1.45 : 1 (轻微不平衡)
# 基线表现: 普遍严重过拟合，不加权时 Recall/F1 偏低。
#
# 策略: 大型数据集+严重过拟合 -> 中等严格的过拟合控制边界 + 探索类别加权
# ==========================================================================

HYPER_PARAMS_hepatoxicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合, Default max_depth=16, min_samples_leaf=1) ---\
        "RandomForestClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_hepa", 100, 1500, 50),
            # 深度: 默认 16。严重过拟合，中等严格控制，上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_hepa", 5, 14, 1), # 相比默认上限降低
            # 分裂所需样本数: 默认 2。提高下限以抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_hepa", 5, 30, 1), # 相比默认下限提高
            # 叶节点所需样本数: 默认 1。提高下限以抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_hepa", 3, 25, 1),  # 相比默认下限提高
            # 特征采样: 探索不同比例，sqrt 是默认起点
            "max_features": hp.choice("max_features_rf_clf_desc_hepa", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_rf_clf_desc_hepa', ['balanced', None]),
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合, Default max_depth=6, gamma=0, reg_alpha=0) ---\
        "XGBClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_hepa", 100, 2000, 50),
            # 深度: 默认 6。严重过拟合，中等严格控制，上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_hepa", 3, 8, 1), # 上限设为 8 (常见 GPU 默认值)
            # 学习率: 宽泛对数范围
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_hepa", np.log(0.005), np.log(0.3)),
            # 子采样: 探索不同比例，控制过拟合
            'subsample': hp.uniform("subsample_xgb_clf_desc_hepa", 0.5, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_hepa", 0.5, 1.0),
            # gamma: 默认 0。提高下限以增强正则化，探索更大的 gamma 值。
            'gamma': hp.uniform("gamma_xgb_clf_desc_hepa", 0.1, 5.0),
            # 正则化 (alpha/lambda): 默认 0/1。对数尺度探索更强正则化，下限高于默认。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_hepa", np.log(1e-3), np.log(10)), # 下限设为 1e-3
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_hepa", np.log(1.0), np.log(10)), # 下限设为 1.0
            # scale_pos_weight: 数据集不平衡 (1.45:1)。探索类别加权，范围围绕 1.45，相对保守。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_hepa", 1.0, 2.0),
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- SVC 模型参数 (基线有过拟合, Default C=1.0, gamma='scale') ---\
        "SVC": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_svc_clf_desc_hepa", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # gamma: 默认 'scale'。探索对数尺度范围，上限降低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_hepa", np.log(1e-6), np.log(0.5)), # 上限设为 0.5
            # kernel: 探索不同核
            'kernel': hp.choice('kernel_svc_clf_desc_hepa', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_svc_clf_desc_hepa', ['balanced', None]),
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_hepa', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 probability=True, random_state 在目标函数中
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, Default depth=6/8/16, l2_leaf_reg=3.0) ---\
        "CatBoostClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_hepa', 100, 1500, 50),
            # 深度: 默认 6/8。严重过拟合，中等严格控制，上限设为中等。
            'depth': hp.quniform('depth_cat_clf_desc_hepa', 4, 8, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化，下限高于默认。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_hepa', np.log(3.0), np.log(30)), # 下限设为 3.0
            # 学习率: 宽泛对数范围
            'learning_rate': hp.loguniform('lr_cat_clf_desc_hepa', np.log(0.005), np.log(0.2)),
             # Bagging temperature: 探索不同值
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_hepa', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项探索类别加权。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_hepa', ['Balanced', 'SqrtBalanced']),
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- LogisticRegression 模型参数 (基线有过拟合, Default C=1.0, max_iter=100) ---\
        "LogisticRegression": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_logreg_clf_desc_hepa", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # max_iter: 默认 100 (非常低)。必须设置高上限以保证收敛。
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_hepa", 10000, 30000, 1000), # 提高上限
             'solver_config': hp.choice('solver_config_logreg_desc_hepa', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_desc_hepa', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_hepa', ['balanced', None]),
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_hepa', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 penalty='l2', solver='qn' 等在目标函数中
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 (高维稀疏) ===
    'Morgan': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
            # 指纹参数: 固定范围 (按你的要求)
            "radius": hp.quniform("radius_rf_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_hepa", 100, 5000, 100),
            # 模型参数: 类似描述符，但可能需要更严格的过拟合控制 (高维稀疏性)
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_hepa", 100, 1500, 50),
            # 深度: 相比描述符上限更低以应对高维过拟合
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_hepa", 4, 12, 1),
            # 分裂/叶节点样本数: 相比描述符下限更高以应对高维稀疏性
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_hepa", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_hepa", 5, 30, 1),
            # 特征采样: 探索更小的特征比例
            "max_features": hp.choice("max_features_rf_clf_morgan_hepa", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_hepa', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
         },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_hepa", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_hepa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_hepa", 3, 8, 1), # 上限低
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_hepa", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_hepa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_hepa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_hepa", 0.1, 5.0), # 下限高
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_hepa", np.log(1e-2), np.log(10)), # 下限高
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_hepa", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.45，相对保守。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_hepa", 1.0, 2.0),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_hepa", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_hepa", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_hepa", np.log(1e-6), np.log(0.5)), # gamma 对二元高维特征可能需要非常小的值
            'kernel': hp.choice('kernel_svc_clf_morgan_hepa', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_hepa', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_hepa", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_hepa', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_hepa', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_hepa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_hepa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_hepa', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_hepa', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_hepa", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_hepa", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_hepa", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_hepa", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_hepa', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_morgan_hepa', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_hepa', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 (高维稀疏计数) ===
    'Morgan_count': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_rf_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_hepa", 100, 5000, 100),
            # 模型参数: 类似 Morgan Binary，但计数特征
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_hepa", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_hepa", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_hepa", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_hepa", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_hepa", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_c_hepa', ['balanced', None]),
            # scaler: 计数指纹需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_hepa", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_hepa", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_hepa", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_hepa", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_hepa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_hepa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_hepa", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_hepa", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_hepa", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.45，相对保守。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_hepa", 1.0, 2.0),
            # scaler: 计数指纹需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_hepa", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_c_hepa", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_hepa", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_hepa', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项。只支持多分类
            'class_weight': hp.choice('cw_svc_clf_morgan_c_hepa', ['balanced', None]),
            # scaler: 计数指纹需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_morgan_c_hepa', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_hepa", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_c_hepa', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_hepa', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_hepa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_hepa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_hepa', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_hepa', ['Balanced', 'SqrtBalanced']),
            # scaler: 计数指纹需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_c_hepa", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_hepa", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_c_hepa", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_hepa", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_hepa', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_morgan_c_hepa', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_hepa', ['balanced', None]),
            # scaler: 计数指纹需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_hepa', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 (固定维度 150+) ===
    'MACCS': {
        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_hepa", 100, 1500, 50),
            # 维度低，但过拟合严重。上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_hepa", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_hepa", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_hepa", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_hepa", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_maccs_hepa', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_hepa", 100, 2000, 50),
             # 维度低，但过拟合严重。上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_hepa", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_hepa", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_hepa", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_hepa", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_hepa", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_hepa", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_hepa", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.45，相对保守。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_hepa", 1.0, 2.0),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_hepa", np.log(0.001), np.log(1.0)), # C 上限降低
            "gamma": hp.loguniform("gamma_svc_clf_maccs_hepa", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_hepa', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_maccs_hepa', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_hepa', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_hepa', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_hepa', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_hepa', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_hepa', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_hepa', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_hepa", np.log(0.001), np.log(1.0)), # C 上限降低
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_hepa", 10000, 30000, 1000), # 高上限
            'solver_config': hp.choice('solver_config_logreg_maccs_hepa', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_maccs_hepa', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_hepa', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    }
}

# 以上是针对 hepatoxicity_C_cleaned 数据集的超参数配置

# ==========================================================================
# Version A: 二分类问题超参数搜索空间
# 针对数据集: HLM_C_cleaned
# 样本数量: 3647 (大型数据集)
# 类别不平衡比例: 负样本 : 正样本 ≈ 1.72 : 1 (轻微不平衡)
# 基线表现: 普遍严重过拟合，不加权时 Recall/F1 偏低。
#
# 策略: 大型数据集+严重过拟合 -> 中等严格的过拟合控制边界 + 探索类别加权
# ==========================================================================

HYPER_PARAMS_HLM_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合, Default max_depth=16, min_samples_leaf=1) ---\
        "RandomForestClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_hlm", 100, 1500, 50),
            # 深度: 默认 16。严重过拟合，中等严格控制，上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_hlm", 5, 14, 1),
            # 分裂所需样本数: 默认 2。提高下限以抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_hlm", 5, 30, 1),
            # 叶节点所需样本数: 默认 1。提高下限以抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_hlm", 3, 25, 1),
            # 特征采样: 探索不同比例，sqrt 是默认起点
            "max_features": hp.choice("max_features_rf_clf_desc_hlm", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_rf_clf_desc_hlm', ['balanced', None]),
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合, Default max_depth=6, gamma=0, reg_alpha=0) ---\
        "XGBClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_hlm", 100, 2000, 50),
            # 深度: 默认 6。严重过拟合，中等严格控制，上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_hlm", 3, 8, 1),
            # 学习率: 宽泛对数范围
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_hlm", np.log(0.005), np.log(0.3)),
            # 子采样: 探索不同比例，控制过拟合
            'subsample': hp.uniform("subsample_xgb_clf_desc_hlm", 0.5, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_hlm", 0.5, 1.0),
            # gamma: 默认 0。提高下限以增强正则化，探索更大的 gamma 值。
            'gamma': hp.uniform("gamma_xgb_clf_desc_hlm", 0.1, 5.0),
            # 正则化 (alpha/lambda): 默认 0/1。对数尺度探索更强正则化，下限高于默认。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_hlm", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_hlm", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡 (1.72:1)。探索类别加权，范围围绕 1.72，相对保守。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_hlm", 1.2, 2.2),
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- SVC 模型参数 (基线有过拟合, Default C=1.0, gamma='scale') ---\
        "SVC": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_svc_clf_desc_hlm", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # gamma: 默认 'scale'。探索对数尺度范围，上限降低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_hlm", np.log(1e-6), np.log(0.5)), # 上限设为 0.5
            # kernel: 探索不同核
            'kernel': hp.choice('kernel_svc_clf_desc_hlm', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_svc_clf_desc_hlm', ['balanced', None]),
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_hlm', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 probability=True, random_state 在目标函数中
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, Default depth=6/8/16, l2_leaf_reg=3.0) ---\
        "CatBoostClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_hlm', 100, 1500, 50),
            # 深度: 默认 6/8。严重过拟合，中等严格控制，上限设为中等。
            'depth': hp.quniform('depth_cat_clf_desc_hlm', 4, 8, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化，下限高于默认。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_hlm', np.log(3.0), np.log(30)),
            # 学习率: 宽泛对数范围
            'learning_rate': hp.loguniform('lr_cat_clf_desc_hlm', np.log(0.005), np.log(0.2)),
             # Bagging temperature: 探索不同值
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_hlm', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_hlm', ['Balanced', 'SqrtBalanced']),
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- LogisticRegression 模型参数 (基线有过拟合, Default C=1.0, max_iter=100) ---\
        "LogisticRegression": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_logreg_clf_desc_hlm", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # max_iter: 默认 100 (非常低)。必须设置高上限以保证收敛。
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_hlm", 10000, 30000, 1000), # 提高上限
            'solver_config': hp.choice('solver_config_logreg_desc_hlm', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_desc_hlm', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_desc_hlm', ['balanced', None]),
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_hlm', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 penalty='l2', solver='qn' 等在目标函数中
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 (高维稀疏) ===
    'Morgan': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
            # 指纹参数: 固定范围 (按你的要求)
            "radius": hp.quniform("radius_rf_clf_morgan_hlm", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_hlm", 100, 5000, 100),
            # 模型参数: 类似描述符，但可能需要更严格的过拟合控制 (高维稀疏性)
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_hlm", 100, 1500, 50),
            # 深度: 相比描述符上限更低以应对高维过拟合
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_hlm", 4, 12, 1),
            # 分裂/叶节点样本数: 相比描述符下限更高以应对高维稀疏性
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_hlm", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_hlm", 5, 30, 1),
            # 特征采样: 探索更小的特征比例
            "max_features": hp.choice("max_features_rf_clf_morgan_hlm", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_hlm', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
         },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_hlm", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_hlm", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_hlm", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_hlm", 3, 8, 1), # 上限低
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_hlm", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_hlm", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_hlm", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_hlm", 0.1, 5.0), # 下限高
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_hlm", np.log(1e-3), np.log(10)), # 下限高
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_hlm", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.72，相对保守。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_hlm", 1.2, 2.2),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_hlm", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_hlm", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_hlm", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_hlm", np.log(1e-6), np.log(0.5)), # gamma 对二元高维特征可能需要非常小的值
            'kernel': hp.choice('kernel_svc_clf_morgan_hlm', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_hlm', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_hlm", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_hlm", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_hlm', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_hlm', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_hlm', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_hlm', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_hlm', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_hlm', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_hlm", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_hlm", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_hlm", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_hlm", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_hlm', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_morgan_hlm', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_hlm', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 (高维稀疏计数) ===
    'Morgan_count': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_rf_clf_morgan_c_hlm", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_hlm", 100, 5000, 100),
            # 模型参数: 类似 Morgan Binary，但计数特征
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_hlm", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_hlm", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_hlm", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_hlm", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_hlm", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_c_hlm', ['balanced', None]),
            # scaler: 计数指纹需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_c_hlm", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_hlm", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_hlm", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_hlm", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_hlm", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_hlm", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_hlm", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_hlm", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_hlm", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_hlm", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.72，相对保守。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_hlm", 1.2, 2.2),
            # scaler: 计数指纹需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_c_hlm", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_hlm", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_c_hlm", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_hlm", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_hlm', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项。只支持多分类
            'class_weight': hp.choice('cw_svc_clf_morgan_c_hlm', ['balanced', None]),
            # scaler: 计数指纹需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_morgan_c_hlm', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_c_hlm", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_hlm", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_c_hlm', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_hlm', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_hlm', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_hlm', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_hlm', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_hlm', ['Balanced', 'SqrtBalanced']),
            # scaler: 计数指纹需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_c_hlm", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_hlm", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_c_hlm", np.log(0.001), np.log(1.0)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_hlm", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_hlm', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_morgan_c_hlm', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_hlm', ['balanced', None]),
            # scaler: 计数指纹需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_hlm', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 (固定维度 150+) ===
    'MACCS': {
        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_hlm", 100, 1500, 50),
            # 维度低，但过拟合严重。上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_hlm", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_hlm", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_hlm", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_hlm", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_maccs_hlm', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_hlm", 100, 2000, 50),
             # 维度低，但过拟合严重。上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_hlm", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_hlm", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_hlm", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_hlm", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_hlm", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_hlm", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_hlm", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.72，相对保守。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_hlm", 1.2, 2.2),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_hlm", np.log(0.001), np.log(1.0)), # C 上限降低
            "gamma": hp.loguniform("gamma_svc_clf_maccs_hlm", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_hlm', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_maccs_hlm', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_hlm', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_hlm', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_hlm', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_hlm', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_hlm', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_hlm', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_hlm", np.log(0.001), np.log(1.0)), # C 上限降低
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_hlm", 10000, 30000, 1000), # 高上限
            'solver_config': hp.choice('solver_config_logreg_maccs_hlm', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_maccs_hlm', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_hlm', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    }
}
# ==========================================================================
# 以上是针对 HLM_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version A: 二分类问题超参数搜索空间
# 针对数据集: PBT_C_cleaned
# 样本数量: 2656 (大型数据集)
# 类别不平衡比例: 负样本 : 正样本 ≈ 13.92 : 1 (严重不平衡)
# 基线表现: 普遍严重过拟合，不加权时 Recall/F1 极低。
#
# 策略: 大型数据集+严重过拟合+严重不平衡 -> 强力控制过拟合 + 最重点探索类别加权
# ==========================================================================

HYPER_PARAMS_PBT_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合, Default max_depth=16, min_samples_leaf=1) ---\
        "RandomForestClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_pbt", 100, 1500, 50),
            # 深度: 默认 16。严重过拟合，中等严格控制，上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_pbt", 5, 14, 1),
            # 分裂所需样本数: 默认 2。提高下限以抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_pbt", 5, 30, 1),
            # 叶节点所需样本数: 默认 1。提高下限以抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_pbt", 3, 25, 1),
            # 特征采样: 探索不同比例
            "max_features": hp.choice("max_features_rf_clf_desc_pbt", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。严重不平衡，必须包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_desc_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合, Default max_depth=6, gamma=0, reg_alpha=0) ---\
        "XGBClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_pbt", 100, 2000, 50),
            # 深度: 默认 6。严重过拟合，中等严格控制，上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_pbt", 3, 8, 1),
            # 学习率: 宽泛对数范围
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_pbt", np.log(0.005), np.log(0.3)),
            # 子采样: 探索不同比例，控制过拟合
            'subsample': hp.uniform("subsample_xgb_clf_desc_pbt", 0.5, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_pbt", 0.5, 1.0),
            # gamma: 默认 0。提高下限以增强正则化。
            'gamma': hp.uniform("gamma_xgb_clf_desc_pbt", 0.1, 5.0),
            # 正则化 (alpha/lambda): 默认 0/1。对数尺度探索更强正则化，下限高于默认。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_pbt", np.log(1e-2), np.log(10)), # 下限设为 1e-2
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_pbt", np.log(1.0), np.log(10)), # 下限设为 1.0
            # scale_pos_weight: 严重不平衡 (13.92:1)。必须强力探索类别加权，范围围绕 13.92。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_pbt", 10.0, 20.0), # 探索范围宽
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- SVC 模型参数 (基线严重过拟合, Default C=1.0, gamma='scale') ---\
        "SVC": {
            # C: 默认 1.0。严重过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_svc_clf_desc_pbt", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # gamma: 默认 'scale'。探索对数尺度范围，上限降低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_pbt", np.log(1e-6), np.log(0.1)), # 上限设为 0.1
            # kernel: 探索不同核
            'kernel': hp.choice('kernel_svc_clf_desc_pbt', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。严重不平衡，必须包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_desc_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_pbt', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 probability=True, random_state 在目标函数中
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, Default depth=6/8/16, l2_leaf_reg=3.0) ---\
        "CatBoostClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_pbt', 100, 1500, 50),
            # 深度: 默认 6/8。严重过拟合，中等严格控制，上限设为中等低。
            'depth': hp.quniform('depth_cat_clf_desc_pbt', 4, 8, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化，下限高于默认。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_pbt', np.log(3.0), np.log(30)),
            # 学习率: 宽泛对数范围
            'learning_rate': hp.loguniform('lr_cat_clf_desc_pbt', np.log(0.005), np.log(0.2)),
             # Bagging temperature: 探索不同值
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_pbt', 0, 2.0),
            # auto_class_weights: 严重不平衡。必须包含 Balanced/SqrtBalanced 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_pbt', ['Balanced', 'SqrtBalanced']), # 不包含 None 选项
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合, Default C=1.0, max_iter=100) ---\
        "LogisticRegression": {
            # C: 默认 1.0。严重过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_logreg_clf_desc_pbt", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # max_iter: 默认 100 (非常低)。必须设置高上限以保证收敛。
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_pbt", 10000, 30000, 1000), # 提高上限
             # class_weight: cuML LogReg 支持 class_weight。严重不平衡，必须包含 balanced 选项。
             'class_weight': hp.choice('cw_logreg_clf_desc_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_pbt', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 penalty='l2', solver='qn' 等在目标函数中
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 (高维稀疏) ===
    'Morgan': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
            # 指纹参数: 固定范围 (按你的要求)
            "radius": hp.quniform("radius_rf_clf_morgan_pbt", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_pbt", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制 (高维稀疏性)
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_pbt", 100, 800, 50),
            # 深度: 上限非常低
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_pbt", 3, 8, 1),
            # 分裂/叶节点样本数: 下限非常高
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_pbt", 15, 60, 1), # 下限非常高
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_pbt", 10, 40, 1),  # 下限非常高
            # 特征采样: 探索更小的特征比例
            "max_features": hp.choice("max_features_rf_clf_morgan_pbt", ['sqrt', 'log2', 0.2, 0.3]),
            # class_weight: RF 支持 class_weight。数据集不平衡，必须包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
         },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_pbt", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_pbt", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_pbt", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_pbt", 2, 5, 1), # 上限低
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_pbt", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_pbt", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_pbt", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_pbt", 0.5, 5.0), # 下限高
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_pbt", np.log(1e-1), np.log(10)), # 下限高
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_pbt", np.log(2.0), np.log(10)), # 下限高
            # scale_pos_weight: 严重不平衡 (13.92:1)。必须强力探索类别加权，范围围绕 13.92。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_pbt", 10.0, 20.0), # 探索范围宽
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合, 但 SVC 表现相对较好) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_pbt", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_pbt", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_pbt", np.log(0.001), np.log(0.1)), # C 上限低
            "gamma": hp.loguniform("gamma_svc_clf_morgan_pbt", np.log(1e-7), np.log(0.01)), # gamma 上限低
            'kernel': hp.choice('kernel_svc_clf_morgan_pbt', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。必须包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线非常严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_pbt", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_pbt", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_pbt', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_pbt', 3, 6, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_pbt', np.log(5.0), np.log(50)), # 下限高
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_pbt', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_pbt', 0, 2.0),
            # auto_class_weights: 严重不平衡。必须包含 Balanced/SqrtBalanced 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_pbt', ['Balanced', 'SqrtBalanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线非常严重过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_pbt", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_pbt", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限非常低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_pbt", np.log(0.001), np.log(0.1)), # C 上限低
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_pbt", 10000, 30000, 1000), # 高上限
             # class_weight: cuML LogReg 支持 class_weight。严重不平衡，必须包含 balanced 选项。
             'class_weight': hp.choice('cw_logreg_clf_morgan_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 (高维稀疏计数) ===
    'Morgan_count': {
         # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
         "RandomForestClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_rf_clf_morgan_c_pbt", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_pbt", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_pbt", 100, 800, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_pbt", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_pbt", 10, 50, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_pbt", 5, 30, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_pbt", ['sqrt', 'log2', 0.3, 0.5]),
            # class_weight: RF 支持 class_weight。数据集不平衡，必须包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_c_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 计数指纹需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_c_pbt", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_pbt", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_pbt", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_pbt", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_pbt", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_pbt", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_pbt", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_pbt", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_pbt", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_pbt", np.log(2.0), np.log(10)),
            # scale_pos_weight: 严重不平衡 (13.92:1)。必须强力探索类别加权，范围围绕 13.92。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_pbt", 10.0, 20.0),
            # scaler: 计数指纹需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合, 表现相对较好) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_c_pbt", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_pbt", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_c_pbt", np.log(0.001), np.log(0.1)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_pbt", np.log(1e-6), np.log(0.01)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_pbt', ['rbf', 'linear', 'poly']),
            # class_weight: 数据集不平衡。必须包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_c_pbt', ['balanced']),
            # scaler: 计数指纹需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_morgan_c_pbt', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostClassifier 模型参数 (基线非常严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_c_pbt", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_pbt", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_c_pbt', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_pbt', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_pbt', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_pbt', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_pbt', 0, 2.0),
            # auto_class_weights: 严重不平衡。必须包含 Balanced/SqrtBalanced 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_pbt', ['Balanced', 'SqrtBalanced']),
            # scaler: 计数指纹需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线非常严重过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_c_pbt", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_pbt", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限非常低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_c_pbt", np.log(0.001), np.log(0.1)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_pbt", 10000, 30000, 1000),
            'solver_config': hp.choice('solver_config_logreg_morgan_c_pbt', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_morgan_c_pbt', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_morgan_c_pbt', ['balanced']),
            # scaler: 计数指纹需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_pbt', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 (固定维度 150+) ===
    'MACCS': {
        # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_pbt", 100, 1500, 50),
            # 维度低，但过拟合严重。上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_pbt", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_pbt", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_pbt", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_pbt", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。严重不平衡，必须包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_maccs_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_pbt", 100, 2000, 50),
             # 维度低，但过拟合严重。上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_pbt", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_pbt", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_pbt", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_pbt", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_pbt", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_pbt", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_pbt", np.log(1.0), np.log(10)),
            # scale_pos_weight: 严重不平衡 (13.92:1)。必须强力探索类别加权，范围围绕 13.92。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_pbt", 10.0, 20.0),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_pbt", np.log(0.001), np.log(0.1)), # C 上限低
            "gamma": hp.loguniform("gamma_svc_clf_maccs_pbt", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_pbt', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。必须包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_maccs_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_pbt', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_pbt', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_pbt', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_pbt', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_pbt', 0, 2.0),
            # auto_class_weights: 严重不平衡。必须包含 Balanced/SqrtBalanced 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_pbt', ['Balanced', 'SqrtBalanced']), # 不包含 None 选项
        },

        # --- LogisticRegression 模型参数 (基线非常严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_pbt", np.log(0.001), np.log(0.1)), # C 上限低
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_pbt", 10000, 30000, 1000), # 高上限
            'solver_config': hp.choice('solver_config_logreg_maccs_pbt', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    # 'saga' 支持多种正则化，让 hyperopt 在 l1 和 l2 中选择
                    'penalty_config': hp.choice('penalty_saga_maccs_pbt', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    # 'lbfgs' 只支持 'l2'，所以 penalty 是固定的
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
            'class_weight': hp.choice('cw_logreg_clf_maccs_pbt', ['balanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    }
}
# ==========================================================================
# 以上是针对 PBT_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version A: 二分类问题超参数搜索空间
# 针对数据集: PFAS_dataset_C_cleaned
# 样本数量: 2274 (大型数据集)
# 类别不平衡比例: 负样本 : 正样本 ≈ 4.48 : 1 (中等不平衡)
# 基线表现: 普遍严重过拟合，不加权时 Recall/F1 偏低。SVR/CatBoost+Descriptors/Morgan_count 基线 AUC 相对较高。
#
# 策略: 大型数据集+严重过拟合 -> 中等严格的过拟合控制边界 + 重点探索类别加权
# ==========================================================================

HYPER_PARAMS_PFAS_dataset_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合, Default max_depth=16, min_samples_leaf=1) ---\
        "RandomForestClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_pfas", 100, 1500, 50),
            # 深度: 默认 16。严重过拟合，中等严格控制，上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_pfas", 5, 14, 1), # 相比默认上限降低
            # 分裂所需样本数: 默认 2。提高下限以抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_pfas", 5, 30, 1), # 相比默认下限提高
            # 叶节点所需样本数: 默认 1。提高下限以抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_pfas", 3, 25, 1),  # 相比默认下限提高
            # 特征采样: 探索不同比例，sqrt 是默认起点
            "max_features": hp.choice("max_features_rf_clf_desc_pfas", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_rf_clf_desc_pfas', ['balanced', None]),
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合, Default max_depth=6, gamma=0, reg_alpha=0) ---\
        "XGBClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_pfas", 100, 2000, 50),
            # 深度: 默认 6。严重过拟合，中等严格控制，上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_pfas", 3, 8, 1), # 上限设为 8 (常见 GPU 默认值)
            # 学习率: 宽泛对数范围
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_pfas", np.log(0.005), np.log(0.3)),
            # 子采样: 探索不同比例，控制过拟合
            'subsample': hp.uniform("subsample_xgb_clf_desc_pfas", 0.5, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_pfas", 0.5, 1.0),
            # gamma: 默认 0。提高下限以增强正则化，探索更大的 gamma 值。
            'gamma': hp.uniform("gamma_xgb_clf_desc_pfas", 0.1, 5.0),
            # 正则化 (alpha/lambda): 默认 0/1。对数尺度探索更强正则化，下限高于默认。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_pfas", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_pfas", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡 (4.48:1)。重点探索类别加权，范围围绕 4.48。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_pfas", 3.5, 6.0), # 范围围绕 4.48
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- SVC 模型参数 (基线有过拟合, Default C=1.0, gamma='scale') ---\
        "SVC": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_svc_clf_desc_pfas", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # gamma: 默认 'scale'。探索对数尺度范围，上限降低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_pfas", np.log(1e-6), np.log(0.5)), # 上限设为 0.5
            # kernel: 探索不同核
            'kernel': hp.choice('kernel_svc_clf_desc_pfas', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_svc_clf_desc_pfas', ['balanced', None]),
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_pfas', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 probability=True, random_state 在目标函数中
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, Default depth=6/8/16, l2_leaf_reg=3.0) ---\
        "CatBoostClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_pfas', 100, 1500, 50),
            # 深度: 默认 6/8。严重过拟合，中等严格控制，上限设为中等。
            'depth': hp.quniform('depth_cat_clf_desc_pfas', 4, 8, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化，下限高于默认。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_pfas', np.log(3.0), np.log(30)),
            # 学习率: 宽泛对数范围
            'learning_rate': hp.loguniform('lr_cat_clf_desc_pfas', np.log(0.005), np.log(0.2)),
             # Bagging temperature: 探索不同值
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_pfas', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项探索类别加权。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_pfas', ['Balanced', 'SqrtBalanced']),
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- LogisticRegression 模型参数 (基线有过拟合, Default C=1.0, max_iter=100) ---\
        "LogisticRegression": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_logreg_clf_desc_pfas", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # max_iter: 默认 100 (非常低)。必须设置高上限以保证收敛。
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_pfas", 10000, 30000, 1000), # 提高上限
             'solver_config': hp.choice('solver_config_logreg_desc_pfas', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_pfas', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_desc_pfas', ['balanced', None]),
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_pfas', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 penalty='l2', solver='qn' 等在目标函数中
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 (高维稀疏) ===
    'Morgan': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
            # 指纹参数: 固定范围 (按你的要求)
            "radius": hp.quniform("radius_rf_clf_morgan_pfas", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_pfas", 100, 5000, 100),
            # 模型参数: 类似描述符，但可能需要更严格的过拟合控制 (高维稀疏性)
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_pfas", 100, 1500, 50),
            # 深度: 相比描述符上限更低以应对高维过拟合
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_pfas", 4, 12, 1),
            # 分裂/叶节点样本数: 相比描述符下限更高以应对高维稀疏性
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_pfas", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_pfas", 5, 30, 1),
            # 特征采样: 探索更小的特征比例
            "max_features": hp.choice("max_features_rf_clf_morgan_pfas", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_pfas', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
         },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_pfas", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_pfas", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_pfas", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_pfas", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_pfas", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_pfas", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_pfas", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_pfas", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_pfas", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_pfas", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 4.48。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_pfas", 3.5, 6.0),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_pfas", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_pfas", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_pfas", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_pfas", np.log(1e-6), np.log(0.1)), # gamma 对二元高维特征可能需要非常小的值
            'kernel': hp.choice('kernel_svc_clf_morgan_pfas', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_pfas', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_pfas", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_pfas", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_pfas', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_pfas', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_pfas', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_pfas', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_pfas', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_pfas', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_pfas", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_pfas", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_pfas", np.log(0.001), np.log(1.0)), # C 上限设为 1.0
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_pfas", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_morgan_pfas', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_pfas', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_morgan_pfas', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 (高维稀疏计数) ===
    'Morgan_count': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_rf_clf_morgan_c_pfas", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_pfas", 100, 5000, 100),
            # 模型参数: 类似 Morgan Binary，但计数特征
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_pfas", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_pfas", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_pfas", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_pfas", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_pfas", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_c_pfas', ['balanced', None]),
            # scaler: 计数指纹需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_c_pfas", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_pfas", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_pfas", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_pfas", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_pfas", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_pfas", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_pfas", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_pfas", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_pfas", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_pfas", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 4.48。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_pfas", 3.5, 6.0),
            # scaler: 计数指纹需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合, 表现相对较好) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_c_pfas", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_pfas", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_c_pfas", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_pfas", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_pfas', ['rbf', 'linear', 'poly']),
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_c_pfas', ['balanced', None]),
            # scaler: 计数指纹需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_morgan_c_pfas', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, 表现相对较好) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_c_pfas", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_pfas", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_c_pfas', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_pfas', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_pfas', np.log(3.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_pfas', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_pfas', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_pfas', ['Balanced', 'SqrtBalanced']),
            # scaler: 计数指纹需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_c_pfas", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_pfas", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_c_pfas", np.log(0.001), np.log(1.0)), # C 上限设为 1.0
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_pfas", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_morgan_c_pfas', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_pfas', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_morgan_c_pfas', ['balanced', None]),
            # scaler: 计数指纹需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_pfas', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 (固定维度 150+) ===
    'MACCS': {
        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_pfas", 100, 1500, 50),
            # 维度低，但过拟合严重。上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_pfas", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_pfas", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_pfas", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_pfas", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_maccs_pfas', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_pfas", 100, 2000, 50),
             # 维度低，但过拟合严重。上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_pfas", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_pfas", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_pfas", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_pfas", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_pfas", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_pfas", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_pfas", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 4.48。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_pfas", 3.5, 6.0),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_pfas", np.log(0.001), np.log(1.0)), # C 上限降低
            "gamma": hp.loguniform("gamma_svc_clf_maccs_pfas", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_pfas', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_maccs_pfas', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_pfas', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_pfas', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_pfas', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_pfas', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_pfas', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_pfas', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_pfas", np.log(0.001), np.log(1.0)), # C 上限降低
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_pfas", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_maccs_pfas', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_pfas', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_maccs_pfas', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    }
}
# ==========================================================================
# 以上是针对 PFAS_dataset_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version A: 二分类问题超参数搜索空间
# 针对数据集: oral_bioavailability_C_cleaned
# 样本数量: 1586 (中型数据集)
# 类别不平衡比例: 负样本 : 正样本 ≈ 0.80 : 1 (中型，正样本稍多)
# 基线表现: 普遍严重过拟合，不加权时 Recall/F1 偏低（倾向预测正样本）。SVR/CatBoost+Morgan_count/Descriptors 基线 AUC 相对较高。
#
# 策略: 中型数据集+严重过拟合 -> 中等严格的过拟合控制边界 + 探索类别加权
# ==========================================================================

HYPER_PARAMS_oral_bioavailability_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合, Default max_depth=16, min_samples_leaf=1) ---\
        "RandomForestClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_obc", 100, 1500, 50),
            # 深度: 默认 16。严重过拟合，中等严格控制，上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_obc", 5, 14, 1), # 相比默认上限降低
            # 分裂所需样本数: 默认 2。提高下限以抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_obc", 5, 30, 1), # 相比默认下限提高
            # 叶节点所需样本数: 默认 1。提高下限以抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_obc", 3, 25, 1),  # 相比默认下限提高
            # 特征采样: 探索不同比例，sqrt 是默认起点
            "max_features": hp.choice("max_features_rf_clf_desc_obc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_rf_clf_desc_obc', ['balanced', None]),
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合, Default max_depth=6, gamma=0, reg_alpha=0) ---\
        "XGBClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_obc", 100, 2000, 50),
            # 深度: 默认 6。严重过拟合，中等严格控制，上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_obc", 3, 8, 1), # 上限设为 8 (常见 GPU 默认值)
            # 学习率: 宽泛对数范围
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_obc", np.log(0.005), np.log(0.3)),
            # 子采样: 探索不同比例，控制过拟合
            'subsample': hp.uniform("subsample_xgb_clf_desc_obc", 0.5, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_obc", 0.5, 1.0),
            # gamma: 默认 0。提高下限以增强正则化，探索更大的 gamma 值。
            'gamma': hp.uniform("gamma_xgb_clf_desc_obc", 0.1, 5.0),
            # 正则化 (alpha/lambda): 默认 0/1。对数尺度探索更强正则化，下限高于默认。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_obc", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_obc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡 (0.80:1)。探索类别加权，范围围绕 0.80。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_obc", 0.5, 1.0), # 范围围绕 0.80
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- SVC 模型参数 (基线有过拟合, Default C=1.0, gamma='scale') ---\
        "SVC": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_svc_clf_desc_obc", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # gamma: 默认 'scale'。探索对数尺度范围，上限降低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_obc", np.log(1e-6), np.log(0.5)), # 上限设为 0.5
            # kernel: 探索不同核
            'kernel': hp.choice('kernel_svc_clf_desc_obc', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_svc_clf_desc_obc', ['balanced', None]),
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_obc', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 probability=True, random_state 在目标函数中
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, Default depth=6/8/16, l2_leaf_reg=3.0) ---\
        "CatBoostClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_obc', 100, 1500, 50),
            # 深度: 默认 6/8。严重过拟合，中等严格控制，上限设为中等。
            'depth': hp.quniform('depth_cat_clf_desc_obc', 4, 8, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化，下限高于默认。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_obc', np.log(2.0), np.log(30)),
            # 学习率: 宽泛对数范围
            'learning_rate': hp.loguniform('lr_cat_clf_desc_obc', np.log(0.005), np.log(0.2)),
             # Bagging temperature: 探索不同值
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_obc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_obc', ['Balanced', 'SqrtBalanced']),
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- LogisticRegression 模型参数 (基线有过拟合, Default C=1.0, max_iter=100) ---\
        "LogisticRegression": {
            # C: 默认 1.0。有过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_logreg_clf_desc_obc", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # max_iter: 默认 100 (非常低)。必须设置高上限以保证收敛。
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_obc", 10000, 30000, 1000), # 提高上限
             'solver_config': hp.choice('solver_config_logreg_desc_obc', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_obc', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_desc_obc', ['balanced', None]),
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_obc', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 penalty='l2', solver='qn' 等在目标函数中
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 (高维稀疏) ===
    'Morgan': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
            # 指纹参数: 固定范围 (按你的要求)
            "radius": hp.quniform("radius_rf_clf_morgan_obc", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_obc", 100, 5000, 100),
            # 模型参数: 类似描述符，但可能需要更严格的过拟合控制 (高维稀疏性)
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_obc", 100, 1500, 50),
            # 深度: 相比描述符上限更低以应对高维过拟合
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_obc", 4, 12, 1),
            # 分裂/叶节点样本数: 相比描述符下限更高以应对高维稀疏性
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_obc", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_obc", 5, 30, 1),
            # 特征采样: 探索更小的特征比例
            "max_features": hp.choice("max_features_rf_clf_morgan_obc", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_obc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
         },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_obc", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_obc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_obc", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_obc", 2, 6, 1), # 上限低
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_obc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_obc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_obc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_obc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_obc", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_obc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 0.80。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_obc", 0.5, 1.0),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合, 表现相对较好) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_obc", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_obc", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_obc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_obc", np.log(1e-6), np.log(0.1)), # gamma 对二元高维特征可能需要非常小的值
            'kernel': hp.choice('kernel_svc_clf_morgan_obc', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_obc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, 表现相对较好) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_obc", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_obc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_obc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_obc', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_obc', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_obc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_obc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_obc', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_obc", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_obc", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_obc", np.log(0.001), np.log(1.0)), # C 上限设为 1.0
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_obc", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_morgan_obc', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_obc', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_morgan_obc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 (高维稀疏计数) ===
    'Morgan_count': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_rf_clf_morgan_c_obc", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_obc", 100, 5000, 100),
            # 模型参数: 类似 Morgan Binary，但计数特征
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_obc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_obc", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_obc", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_obc", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_obc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_c_obc', ['balanced', None]),
            # scaler: 计数指纹需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_c_obc", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_obc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_obc", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_obc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_obc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_obc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_obc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_obc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_obc", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_obc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 0.80。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_obc", 0.5, 1.0),
            # scaler: 计数指纹需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合, 表现相对较好) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_c_obc", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_obc", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_c_obc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_obc", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_obc', ['rbf', 'linear', 'poly']),
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_c_obc', ['balanced', None]),
            # scaler: 计数指纹需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_morgan_c_obc', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, 表现相对较好) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_c_obc", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_obc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_c_obc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_obc', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_obc', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_obc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_obc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_obc', ['Balanced', 'SqrtBalanced']),
            # scaler: 计数指纹需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_c_obc", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_obc", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_c_obc", np.log(0.001), np.log(1.0)), # C 上限设为 1.0
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_obc", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_morgan_c_obc', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_obc', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_morgan_c_obc', ['balanced', None]),
            # scaler: 计数指纹需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_obc', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 (固定维度 150+) ===
    'MACCS': {
        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_obc", 100, 1500, 50),
            # 维度低，但过拟合严重。上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_obc", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_obc", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_obc", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_obc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_maccs_obc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_obc", 100, 2000, 50),
             # 维度低，但过拟合严重。上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_obc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_obc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_obc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_obc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_obc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_obc", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_obc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 0.80。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_obc", 0.5, 1.0),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_obc", np.log(0.001), np.log(1.0)), # C 上限降低
            "gamma": hp.loguniform("gamma_svc_clf_maccs_obc", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_obc', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_maccs_obc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_obc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_obc', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_obc', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_obc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_obc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_obc', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线有过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_obc", np.log(0.001), np.log(1.0)), # C 上限降低
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_obc", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_maccs_obc', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_obc', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_maccs_obc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    }
}
# ==========================================================================
# 以上是针对 oral_bioavailability_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version A: 二分类问题超参数搜索空间
# 针对数据集: prenatal_development_C_cleaned
# 样本数量: 1236 (中型数据集)
# 类别不平衡比例: 负样本 : 正样本 ≈ 0.89 : 1 (中型，轻微不平衡，正样本稍多)
# 基线表现: 普遍严重过拟合，不加权时 Recall/F1 偏低（倾向预测正样本）。
#
# 策略: 中型数据集+严重过拟合 -> 中等严格的过拟合控制边界 + 探索类别加权
# ==========================================================================

HYPER_PARAMS_prenatal_development_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线严重过拟合, Default max_depth=16, min_samples_leaf=1) ---\
        "RandomForestClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_pdc", 100, 1500, 50),
            # 深度: 默认 16。严重过拟合，中等严格控制，上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_pdc", 5, 14, 1), # 相比默认上限降低
            # 分裂所需样本数: 默认 2。提高下限以抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_pdc", 5, 30, 1), # 相比默认下限提高
            # 叶节点所需样本数: 默认 1。提高下限以抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_pdc", 3, 25, 1),  # 相比默认下限提高
            # 特征采样: 探索不同比例，sqrt 是默认起点
            "max_features": hp.choice("max_features_rf_clf_desc_pdc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_rf_clf_desc_pdc', ['balanced', None]),
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合, Default max_depth=6, gamma=0, reg_alpha=0) ---\
        "XGBClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_pdc", 100, 2000, 50),
            # 深度: 默认 6。严重过拟合，中等严格控制，上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_pdc", 3, 8, 1), # 上限设为 8 (常见 GPU 默认值)
            # 学习率: 宽泛对数范围
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_pdc", np.log(0.005), np.log(0.3)),
            # 子采样: 探索不同比例，控制过拟合
            'subsample': hp.uniform("subsample_xgb_clf_desc_pdc", 0.5, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_pdc", 0.5, 1.0),
            # gamma: 默认 0。提高下限以增强正则化，探索更大的 gamma 值。
            'gamma': hp.uniform("gamma_xgb_clf_desc_pdc", 0.1, 5.0),
            # 正则化 (alpha/lambda): 默认 0/1。对数尺度探索更强正则化，下限高于默认。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_pdc", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_pdc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡 (0.89:1)。探索类别加权，范围围绕 1/0.89 ≈ 1.12。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_pdc", 0.8, 1.5), # 范围围绕 1.12
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- SVC 模型参数 (基线严重过拟合, Default C=1.0, gamma='scale') ---\
        "SVC": {
            # C: 默认 1.0。严重过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_svc_clf_desc_pdc", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # gamma: 默认 'scale'。探索对数尺度范围，上限降低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_pdc", np.log(1e-6), np.log(0.5)), # 上限设为 0.5
            # kernel: 探索不同核
            'kernel': hp.choice('kernel_svc_clf_desc_pdc', ['rbf', 'linear', 'poly']),
            # class_weight: SVC 支持 class_weight。数据集不平衡，包含 balanced 选项以探索类别加权。
            'class_weight': hp.choice('cw_svc_clf_desc_pdc', ['balanced', None]),
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_pdc', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 probability=True, random_state 在目标函数中
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合, Default depth=6/8/16, l2_leaf_reg=3.0) ---\
        "CatBoostClassifier": {
            # 树数量: 通用较宽范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_pdc', 100, 1500, 50),
            # 深度: 默认 6/8。严重过拟合，中等严格控制，上限设为中等。
            'depth': hp.quniform('depth_cat_clf_desc_pdc', 4, 8, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化，下限高于默认。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_pdc', np.log(2.0), np.log(30)),
            # 学习率: 宽泛对数范围
            'learning_rate': hp.loguniform('lr_cat_clf_desc_pdc', np.log(0.005), np.log(0.2)),
             # Bagging temperature: 探索不同值
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_pdc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_pdc', ['Balanced', 'SqrtBalanced']),
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合, Default C=1.0, max_iter=100) ---\
        "LogisticRegression": {
            # C: 默认 1.0。严重过拟合，上限降低以增强正则化，对数尺度探索。
            "C": hp.loguniform("C_logreg_clf_desc_pdc", np.log(0.001), np.log(1.0)), # 上限设为 1.0
            # max_iter: 默认 100 (非常低)。必须设置高上限以保证收敛。
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_pdc", 10000, 30000, 1000), # 提高上限
             'solver_config': hp.choice('solver_config_logreg_desc_pdc', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_pdc', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_desc_pdc', ['balanced', None]),
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_pdc', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 penalty='l2', solver='qn' 等在目标函数中
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 (高维稀疏) ===
    'Morgan': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
            # 指纹参数: 固定范围 (按你的要求)
            "radius": hp.quniform("radius_rf_clf_morgan_pdc", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_pdc", 100, 5000, 100),
            # 模型参数: 类似描述符，但可能需要更严格的过拟合控制 (高维稀疏性)
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_pdc", 100, 1500, 50),
            # 深度: 相比描述符上限更低以应对高维过拟合
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_pdc", 4, 12, 1),
            # 分裂/叶节点样本数: 相比描述符下限更高以应对高维稀疏性
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_pdc", 8, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_pdc", 5, 30, 1),
            # 特征采样: 探索更小的特征比例
            "max_features": hp.choice("max_features_rf_clf_morgan_pdc", ['sqrt', 'log2', 0.3, 0.5, 0.7]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_pdc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
         },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_pdc", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_pdc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_pdc", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_pdc", 2, 6, 1), # 上限低
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_pdc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_pdc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_pdc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_pdc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_pdc", np.log(1e-2), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_pdc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡 (0.89:1)。探索类别加权，范围围绕 1.12。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_pdc", 0.8, 1.5),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_pdc", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_pdc", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_pdc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_pdc", np.log(1e-6), np.log(0.1)), # gamma 对二元高维特征可能需要非常小的值
            'kernel': hp.choice('kernel_svc_clf_morgan_pdc', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_pdc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_pdc", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_pdc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_pdc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_pdc', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_pdc', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_pdc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_pdc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_pdc', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_pdc", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_pdc", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_pdc", np.log(0.001), np.log(1.0)), # C 上限设为 1.0
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_pdc", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_morgan_pdc', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_pdc', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_morgan_pdc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 (高维稀疏计数) ===
    'Morgan_count': {
         # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
         "RandomForestClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_rf_clf_morgan_c_pdc", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_pdc", 100, 5000, 100),
            # 模型参数: 类似 Morgan Binary，但计数特征
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_pdc", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_pdc", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_pdc", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_pdc", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_pdc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_c_pdc', ['balanced', None]),
            # scaler: 计数指纹需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_c_pdc", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_pdc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_pdc", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_pdc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_pdc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_pdc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_pdc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_pdc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_pdc", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_pdc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.12。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_pdc", 0.8, 1.5),
            # scaler: 计数指纹需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线严重过拟合) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_c_pdc", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_pdc", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_c_pdc", np.log(0.001), np.log(1.0)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_pdc", np.log(1e-6), np.log(0.5)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_pdc', ['rbf', 'linear', 'poly']),
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_c_pdc', ['balanced', None]),
            # scaler: 计数指纹需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_morgan_c_pdc', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_c_pdc", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_pdc", 100, 5000, 100),
            # 模型参数: 类似描述符，但中等严格过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_c_pdc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_pdc', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_pdc', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_pdc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_pdc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_pdc', ['Balanced', 'SqrtBalanced']),
            # scaler: 计数指纹需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_c_pdc", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_pdc", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限降低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_c_pdc", np.log(0.001), np.log(1.0)), # C 上限设为 1.0
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_pdc", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_morgan_c_pdc', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_pdc', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_morgan_c_pdc', ['balanced', None]),
            # scaler: 计数指纹需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_pdc', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 (固定维度 150+) ===
    'MACCS': {
        # --- RandomForestClassifier 模型参数 (基线严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_pdc", 100, 1500, 50),
            # 维度低，但过拟合严重。上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_pdc", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_pdc", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_pdc", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_pdc", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_maccs_pdc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_pdc", 100, 2000, 50),
             # 维度低，但过拟合严重。上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_pdc", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_pdc", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_pdc", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_pdc", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_pdc", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_pdc", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_pdc", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 1.12。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_pdc", 0.8, 1.5),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_pdc", np.log(0.001), np.log(1.0)), # C 上限降低
            "gamma": hp.loguniform("gamma_svc_clf_maccs_pdc", np.log(1e-6), np.log(0.1)),
            'kernel': hp.choice('kernel_svc_clf_maccs_pdc', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_maccs_pdc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_pdc', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_pdc', 3, 7, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_pdc', np.log(2.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_pdc', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_pdc', 0, 2.0),
            # auto_class_weights: 数据集不平衡。包含 Balanced/SqrtBalanced/None 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_pdc', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_pdc", np.log(0.001), np.log(1.0)), # C 上限降低
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_pdc", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_maccs_pdc', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_pdc', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_maccs_pdc', ['balanced', None]),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    }
}
# ==========================================================================
# 以上是针对 prenatal_development_C_cleaned 数据集的超参数搜索空间

# ==========================================================================
# Version A: 二分类问题超参数搜索空间
# 针对数据集: oral_carcinogenicity_C_cleaned
# 样本数量: 339 (小型数据集)
# 类别不平衡比例: 负样本 : 正样本 ≈ 4.75 : 1 (小型，中等不平衡)
# 基线表现: 普遍非常严重过拟合，Test Recall/F1 普遍极低。
#
# 策略: 小型数据集+非常严重过拟合 -> 最强力控制过拟合 + 重点探索类别加权
# ==========================================================================

HYPER_PARAMS_oral_carcinogenicity_C_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 (清理后约 250-350 维) ===
    'Molecular_Descriptors': {

        # --- RandomForestClassifier 模型参数 (基线非常严重过拟合, Default max_depth=16, min_samples_leaf=1) ---\
        "RandomForestClassifier": {
            # 树数量: 通用范围，依赖早停
            "n_estimators": hp.quniform("n_est_rf_clf_desc_occ", 100, 800, 50),
            # 深度: 默认 16。非常严重过拟合，最强力控制，上限设为非常低。
            "max_depth": hp.quniform("max_depth_rf_clf_desc_occ", 3, 8, 1), # 上限非常低
            # 分裂所需样本数: 默认 2。提高下限以最强力抑制过拟合。
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_desc_occ", 10, 50, 1), # 下限非常高
            # 叶节点所需样本数: 默认 1。提高下限以最强力抑制过拟合。
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_desc_occ", 5, 30, 1),  # 下限非常高
            # 特征采样: 探索更小的特征比例
            "max_features": hp.choice("max_features_rf_clf_desc_occ", ['sqrt', 'log2', 0.3, 0.5]),
            # class_weight: RF 支持 class_weight。数据集不平衡，必须包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_desc_occ', ['balanced']), # 不包含 None 选项
            # scaler: 描述符需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合, Default max_depth=6, gamma=0, reg_alpha=0) ---\
        "XGBClassifier": {
            # 树数量: 通用范围，依赖早停
            "n_estimators": hp.quniform("n_est_xgb_clf_desc_occ", 100, 1000, 50),
            # 深度: 默认 6。非常严重过拟合，最强力控制，上限设为非常低。
            "max_depth": hp.quniform("max_depth_xgb_clf_desc_occ", 2, 5, 1), # 上限非常低
            # 学习率: 宽泛对数范围
            "learning_rate": hp.loguniform("lr_xgb_clf_desc_occ", np.log(0.01), np.log(0.3)),
            # 子采样: 探索不同比例，控制过拟合
            'subsample': hp.uniform("subsample_xgb_clf_desc_occ", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_desc_occ", 0.6, 1.0),
            # gamma: 默认 0。提高下限以最强力增强正则化。
            'gamma': hp.uniform("gamma_xgb_clf_desc_occ", 0.5, 5.0), # 下限非常高
            # 正则化 (alpha/lambda): 默认 0/1。对数尺度探索更强正则化，下限远高于默认。
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_desc_occ", np.log(1e-1), np.log(10)), # 下限设为 1e-1
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_desc_occ", np.log(2.0), np.log(10)), # 下限设为 2.0
            # scale_pos_weight: 严重不平衡 (4.75:1)。必须强力探索类别加权，范围围绕 4.75。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_desc_occ", 4.0, 8.0), # 范围围绕 4.75
            # scaler: 描述符需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- SVC 模型参数 (基线严重过拟合, Default C=1.0, gamma='scale') ---\
        "SVC": {
            # C: 默认 1.0。非常严重过拟合，上限非常低以最强力增强正则化。
            "C": hp.loguniform("C_svc_clf_desc_occ", np.log(0.001), np.log(0.1)), # 上限设为 0.1
            # gamma: 默认 'scale'。探索对数尺度范围，上限非常低以防过拟合。
            "gamma": hp.loguniform("gamma_svc_clf_desc_occ", np.log(1e-6), np.log(0.01)), # 上限设为 0.01
            # kernel: 探索不同核
            'kernel': hp.choice('kernel_svc_clf_desc_occ', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。必须包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_desc_occ', ['balanced']), # 不包含 None 选项
            # scaler: 描述符需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_desc_occ', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 probability=True, random_state 在目标函数中
        },

        # --- CatBoostClassifier 模型参数 (基线非常严重过拟合, Default depth=6/8/16, l2_leaf_reg=3.0) ---\
        "CatBoostClassifier": {
            # 树数量: 通用范围，依赖早停
            'iterations': hp.quniform('iter_cat_clf_desc_occ', 100, 1000, 50),
            # 深度: 默认 6/8。非常严重过拟合，最强力控制，上限设为非常低。
            'depth': hp.quniform('depth_cat_clf_desc_occ', 3, 6, 1),
            # l2_leaf_reg: 默认 3.0。对数尺度探索更强正则化，下限远高于默认。
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_desc_occ', np.log(5.0), np.log(50)), # 下限设为 5.0
            # 学习率: 宽泛对数范围
            'learning_rate': hp.loguniform('lr_cat_clf_desc_occ', np.log(0.005), np.log(0.2)),
             # Bagging temperature: 探索不同值
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_desc_occ', 0, 2.0),
            # auto_class_weights: 严重不平衡。必须包含 Balanced/SqrtBalanced 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_desc_occ', ['Balanced', 'SqrtBalanced']), # 不包含 None 选项
            # scaler: 描述符需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
            # 固定 GPU 等在目标函数中
        },

        # --- LogisticRegression 模型参数 (基线非常严重过拟合, Default C=1.0, max_iter=100) ---\
        "LogisticRegression": {
            # C: 默认 1.0。非常严重过拟合，上限非常低以最强力增强正则化。
            "C": hp.loguniform("C_logreg_clf_desc_occ", np.log(0.001), np.log(0.1)), # 上限设为 0.1
            # max_iter: 默认 100 (非常低)。必须设置高上限以保证收敛。
            "max_iter": hp.quniform("max_iter_logreg_clf_desc_occ", 10000, 30000, 1000), # 高上限
             'solver_config': hp.choice('solver_config_logreg_desc_occ', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_desc_occ', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_desc_occ', ['balanced']), # 不包含 None 选项
            # scaler: 描述符需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_desc_occ', ['standard', 'minmax', 'maxabs', 'robust'])
            # 固定 penalty='l2', solver='qn' 等在目标函数中
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 (高维稀疏) ===
    'Morgan': {
         # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
         "RandomForestClassifier": {
            # 指纹参数: 固定范围 (按你的要求)
            "radius": hp.quniform("radius_rf_clf_morgan_occ", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_occ", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制 (高维稀疏性)
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_occ", 100, 800, 50),
            # 深度: 上限非常低
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_occ", 3, 8, 1),
            # 分裂/叶节点样本数: 下限非常高
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_occ", 15, 60, 1), # 下限非常高
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_occ", 10, 40, 1),  # 下限非常高
            # 特征采样: 探索更小的特征比例
            "max_features": hp.choice("max_features_rf_clf_morgan_occ", ['sqrt', 'log2', 0.2, 0.3]),
            # class_weight: RF 支持 class_weight。数据集不平衡，必须包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_occ', ['balanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
         },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
            # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_occ", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_occ", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_occ", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_occ", 2, 5, 1), # 上限低
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_occ", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_occ", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_occ", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_occ", 0.5, 5.0), # 下限高
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_occ", np.log(1e-1), np.log(10)), # 下限高
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_occ", np.log(2.0), np.log(10)), # 下限高
            # scale_pos_weight: 严重不平衡 (4.75:1)。必须强力探索类别加权，范围围绕 4.75。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_occ", 4.0, 8.0),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合, 但 SVC 表现相对较好) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_occ", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_occ", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_occ", np.log(0.001), np.log(0.1)), # C 上限低
            "gamma": hp.loguniform("gamma_svc_clf_morgan_occ", np.log(1e-7), np.log(0.01)), # gamma 上限低
            'kernel': hp.choice('kernel_svc_clf_morgan_occ', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。必须包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_occ', ['balanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线非常严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_occ", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_occ", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_occ', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_occ', 3, 6, 1), # 上限低
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_occ', np.log(5.0), np.log(50)), # 下限高
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_occ', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_occ', 0, 2.0),
            # auto_class_weights: 严重不平衡。必须包含 Balanced/SqrtBalanced 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_occ', ['Balanced', 'SqrtBalanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线非常严重过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_occ", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_occ", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限非常低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_occ", np.log(0.001), np.log(0.1)), # C 上限低
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_occ", 10000, 30000, 1000), # 高上限
            'solver_config': hp.choice('solver_config_logreg_morgan_occ', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_occ', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             # class_weight: cuML LogReg 支持 class_weight。数据集不平衡，必须包含 balanced 选项。
             'class_weight': hp.choice('cw_logreg_clf_morgan_occ', ['balanced']), # 不包含 None 选项
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 (高维稀疏计数) ===
    'Morgan_count': {
         # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
         "RandomForestClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_rf_clf_morgan_c_occ", 1, 5, 1),
            "length": hp.quniform("length_rf_clf_morgan_c_occ", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            "n_estimators": hp.quniform("n_est_rf_clf_morgan_c_occ", 100, 800, 50),
            "max_depth": hp.quniform("max_depth_rf_clf_morgan_c_occ", 3, 8, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_morgan_c_occ", 10, 50, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_morgan_c_occ", 5, 30, 1),
            "max_features": hp.choice("max_features_rf_clf_morgan_c_occ", ['sqrt', 'log2', 0.3, 0.5]),
            # class_weight: RF 支持 class_weight。数据集不平衡，必须包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_morgan_c_occ', ['balanced']), # 不包含 None 选项
            # scaler: 计数指纹需要缩放，RF对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_xgb_clf_morgan_c_occ", 1, 5, 1),
            "length": hp.quniform("length_xgb_clf_morgan_c_occ", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            "n_estimators": hp.quniform("n_est_xgb_clf_morgan_c_occ", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_clf_morgan_c_occ", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_morgan_c_occ", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_morgan_c_occ", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_morgan_c_occ", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_morgan_c_occ", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_morgan_c_occ", np.log(1e-1), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_morgan_c_occ", np.log(2.0), np.log(10)),
            # scale_pos_weight: 严重不平衡 (4.75:1)。必须强力探索类别加权，范围围绕 4.75。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_morgan_c_occ", 4.0, 8.0),
            # scaler: 计数指纹需要缩放，XGB对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合, 表现相对较好) ---\
        "SVC": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_svc_clf_morgan_c_occ", 1, 5, 1),
            "length": hp.quniform("length_svc_clf_morgan_c_occ", 100, 5000, 100),
            # 模型参数: 过拟合，C/gamma 上限降低
            "C": hp.loguniform("C_svc_clf_morgan_c_occ", np.log(0.001), np.log(0.1)),
            "gamma": hp.loguniform("gamma_svc_clf_morgan_c_occ", np.log(1e-6), np.log(0.01)),
            'kernel': hp.choice('kernel_svc_clf_morgan_c_occ', ['rbf', 'linear', 'poly']),
            # class_weight: 数据集不平衡。必须包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_morgan_c_occ', ['balanced']),
            # scaler: 计数指纹需要缩放，SVC 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_svc_clf_morgan_c_occ', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostClassifier 模型参数 (基线非常严重过拟合) ---\
        "CatBoostClassifier": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_cat_clf_morgan_c_occ", 1, 5, 1),
            "length": hp.quniform("length_cat_clf_morgan_c_occ", 100, 5000, 100),
            # 模型参数: 最强力过拟合控制
            'iterations': hp.quniform('iter_cat_clf_morgan_c_occ', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_clf_morgan_c_occ', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_morgan_c_occ', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_morgan_c_occ', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_morgan_c_occ', 0, 2.0),
            # auto_class_weights: 严重不平衡。必须包含 Balanced/SqrtBalanced 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_morgan_c_occ', ['Balanced', 'SqrtBalanced']),
            # scaler: 计数指纹需要缩放，CatBoost对缩放不敏感，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线非常严重过拟合) ---\
        "LogisticRegression": {
             # 指纹参数: 固定范围
            "radius": hp.quniform("radius_logreg_clf_morgan_c_occ", 1, 5, 1),
            "length": hp.quniform("length_logreg_clf_morgan_c_occ", 100, 5000, 100),
            # 模型参数: 过拟合，C 上限非常低，max_iter 高上限
            "C": hp.loguniform("C_logreg_clf_morgan_c_occ", np.log(0.001), np.log(0.1)),
            "max_iter": hp.quniform("max_iter_logreg_clf_morgan_c_occ", 10000, 30000, 1000),
             'solver_config': hp.choice('solver_config_logreg_morgan_c_occ', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_morgan_c_occ', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_morgan_c_occ', ['balanced']),
            # scaler: 计数指纹需要缩放，LogReg 需要缩放，包含 scaler 参数
            'scaler': hp.choice('scaler_logreg_clf_morgan_c_occ', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 (固定维度 150+) ===
    'MACCS': {
        # --- RandomForestClassifier 模型参数 (基线非常严重过拟合) ---\
        "RandomForestClassifier": {
            "n_estimators": hp.quniform("n_est_rf_clf_maccs_occ", 100, 1500, 50),
            # 维度低，但过拟合严重。上限设为中等。
            "max_depth": hp.quniform("max_depth_rf_clf_maccs_occ", 5, 14, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_clf_maccs_occ", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_clf_maccs_occ", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_clf_maccs_occ", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # class_weight: RF 支持 class_weight。数据集不平衡，包含 balanced 选项。
            'class_weight': hp.choice('cw_rf_clf_maccs_occ', ['balanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- XGBClassifier 模型参数 (基线非常严重过拟合) ---\
        "XGBClassifier": {
            "n_estimators": hp.quniform("n_est_xgb_clf_maccs_occ", 100, 2000, 50),
             # 维度低，但过拟合严重。上限设为中等低。
            "max_depth": hp.quniform("max_depth_xgb_clf_maccs_occ", 3, 8, 1),
            "learning_rate": hp.loguniform("lr_xgb_clf_maccs_occ", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_clf_maccs_occ", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_clf_maccs_occ", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_clf_maccs_occ", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_clf_maccs_occ", np.log(1e-3), np.log(10)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_clf_maccs_occ", np.log(1.0), np.log(10)),
            # scale_pos_weight: 数据集不平衡。探索类别加权，范围围绕 4.75。
            "scale_pos_weight": hp.uniform("spw_xgb_clf_maccs_occ", 4.0, 8.0),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- SVC 模型参数 (基线有过拟合) ---\
        "SVC": {
            "C": hp.loguniform("C_svc_clf_maccs_occ", np.log(0.001), np.log(0.1)), # C 上限低
            "gamma": hp.loguniform("gamma_svc_clf_maccs_occ", np.log(1e-6), np.log(0.01)),
            'kernel': hp.choice('kernel_svc_clf_maccs_occ', ['rbf', 'linear']), # 仅探索 rbf/linear
            # class_weight: 数据集不平衡。必须包含 balanced 选项。
            'class_weight': hp.choice('cw_svc_clf_maccs_occ', ['balanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- CatBoostClassifier 模型参数 (基线严重过拟合) ---\
        "CatBoostClassifier": {
            'iterations': hp.quniform('iter_cat_clf_maccs_occ', 100, 1000, 50),
            'depth': hp.quniform('depth_cat_clf_maccs_occ', 3, 6, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_clf_maccs_occ', np.log(5.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_clf_maccs_occ', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_clf_maccs_occ', 0, 2.0),
            # auto_class_weights: 严重不平衡。必须包含 Balanced/SqrtBalanced 选项。
            'auto_class_weights': hp.choice('acw_cat_clf_maccs_occ', ['Balanced', 'SqrtBalanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        },

        # --- LogisticRegression 模型参数 (基线非常严重过拟合) ---\
        "LogisticRegression": {
            "C": hp.loguniform("C_logreg_clf_maccs_occ", np.log(0.001), np.log(0.1)), # C 上限低
            "max_iter": hp.quniform("max_iter_logreg_clf_maccs_occ", 10000, 30000, 1000),
             'solver_config': hp.choice('solver_config_logreg_maccs_occ', [
                # --- 分支 1: 使用 'saga' 求解器 ---
                {
                    'solver': 'saga',
                    'penalty_config': hp.choice('penalty_saga_maccs_occ', [
                        {'penalty': 'l1'},
                        {'penalty': 'l2'}
                    ])
                },
                # --- 分支 2: 使用 'lbfgs' 求解器 ---
                {
                    'solver': 'lbfgs',
                    'penalty_config': {
                        'penalty': 'l2'
                    }
                }
            ]),
             'class_weight': hp.choice('cw_logreg_clf_maccs_occ', ['balanced']),
            # scaler: 二元特征不缩放，不包含 scaler 参数 (按最新要求)
        }
    }
}
# ==========================================================================
# 以上是针对 oral_carcinogenicity_C_cleaned 数据集的超参数搜索空间
# ==========================================================================
# 针对数据集: fup_R_cleaned (样本数量: 4045)
# 任务类型: 回归
# 严格基于基线结果分析和设定的过拟合/欠拟合规则 (规则 10, 11) 调整参数范围边界
# ==========================================================================
HYPER_PARAMS_fup_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.90 -> Test 0.45, 中等过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_fup", 100, 1500, 50), # 树数量通用范围，依赖早停
            "max_depth": hp.quniform("max_depth_rf_reg_desc_fup", 8, 20, 1),     # 大型数据集/中等过拟合: 上限高于默认 16，允许探索更深
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_fup", 2, 30, 1), # 下限 >= Default (2)，探索更大值控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_fup", 1, 25, 1),  # 下限 >= Default (1)，探索更大值控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_fup", ['sqrt', 'log2', 0.5, 0.7, 1.0]), # 保持探索不同特征比例
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.96 -> Test 0.28, 明显过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_fup", 100, 2000, 50), # 树数量上限提高，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_fup", 4, 10, 1),     # 明显过拟合/大型数据集: 上限设为低于默认 6，控制复杂度
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_fup", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_fup", 0.6, 1.0), # 通用范围
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_fup", 0.6, 1.0), # 通用范围
            'gamma': hp.uniform("gamma_xgb_reg_desc_fup", 0, 5.0), # 过拟合: 下限 >= Default (0)，探索更大 gamma 增强正则
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_fup", np.log(1e-4), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_fup", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.79 -> Test 0.48, 较好表现) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_fup", np.log(0.001), np.log(10000)), # 较好表现: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_fup", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_fup', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_fup', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_fup', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_fup', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_fup', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.78 -> Test 0.47, 较好表现, 轻微过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_fup', 100, 2000, 50), # 迭代次数上限提高，依赖早停
            'depth': hp.quniform('depth_cat_reg_desc_fup', 4, 10, 1), # 轻微过拟合/大型数据集: 上限设为常见 GPU 默认 8-10
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_fup', np.log(3.0), np.log(30)), # 对数尺度，下限 >= Default (3.0)，探索更强正则化
            'learning_rate': hp.loguniform('lr_cat_reg_desc_fup', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_fup', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in objective
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.57 -> Test 0.30, 表现一般) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_fup', np.log(1e-5), np.log(10000)), # 表现一般: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_fup', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test 0.00, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_fup', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_fup', ['cd']), # 提高迭代次数上限
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_fup', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.64 -> Test 0.28, 中等过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_fup", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_fup", 6, 18, 1), # 考虑指纹维度，上限相对 Descriptors 稍保守
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_fup", 2, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_fup", 1, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_fup", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.90 -> Test 0.27, 明显过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_fup", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_fup", 3, 8, 1), # 明显过拟合/指纹维度高: 上限设为低于默认 6，控制复杂度
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_fup", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_fup", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_fup", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_fup", 0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_fup", np.log(1e-4), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_fup", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.84 -> Test 0.32, 尚可表现) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_fup", np.log(0.001), np.log(10000)), # 较好表现: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_morgan_fup", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_fup', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_fup', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_morgan_fup', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_fup', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.71 -> Test 0.29, 中等过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_fup', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_fup', 4, 8, 1), # 中等过拟合/指纹维度高: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_fup', np.log(3.0), np.log(30)), # 对数尺度，下限 >= Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_fup', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_fup', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.67 -> Test -0.09, 表现差/无效) ---
        # Default: alpha=1.0
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_fup', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test 0.00, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_fup', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_morgan_fup', ['cd']), # 提高迭代次数上限
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.69 -> Test 0.35, 中等过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_fup", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_fup", 8, 20, 1), # 中等过拟合/大型数据集: 上限高于常见 GPU 默认 8
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_fup", 2, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_fup", 1, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_fup", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.89 -> Test 0.36, 明显过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_fup", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_fup", 4, 10, 1), # 明显过拟合: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_fup", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_fup", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_fup", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_fup", 0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_fup", np.log(1e-4), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_fup", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.86 -> Test 0.34, 较好表现) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_fup", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_fup", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_fup', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_fup', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_fup', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_fup', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_fup', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.70 -> Test 0.41, 较好表现, 轻微过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_fup', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_fup', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_fup', np.log(1e-2), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_fup', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_fup', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.70 -> Test -0.15, 表现差/无效) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_fup', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_fup', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test 0.00, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_fup", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_fup", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_fup', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_morgan_c_fup', ['cd']), # 提高迭代次数上限
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_fup', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.85 -> Test 0.34, 中等过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_fup", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_fup", 5, 16, 1), # 中等过拟合: 上限 <= Default (16)
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_fup", 2, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_fup", 1, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_fup", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.92 -> Test 0.17, 明显过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_fup", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_fup", 3, 6, 1), # 明显过拟合: 上限 <= Default (6)
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_fup", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_fup", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_fup", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_fup", 0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_fup", np.log(1e-4), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_fup", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.76 -> Test 0.41, 较好表现) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_fup", np.log(0.001), np.log(10000)), # 较好表现: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_maccs_fup", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_fup', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_fup', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_maccs_fup', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_fup', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.72 -> Test 0.40, 较好表现, 轻微过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_fup', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_fup', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_fup', np.log(1e-2), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_fup', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_fup', 0, 2.0),
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.41 -> Test 0.27, 表现一般) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_fup', np.log(1e-5), np.log(10000)), # 表现一般: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test 0.00, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_fup', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_maccs_fup', ['cd']), # 提高迭代次数上限
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是针对 fup_R_cleaned 数据集的超参数搜索空间

# HYPER_PARAMS_clin_fup_R_cleaned
# 针对数据集: clin_fup_R_cleaned (样本数量: 2050)
# 任务类型: 回归
# 整体策略要点: 大型数据集，基线中等过拟合。树模型控制过拟合但可探索稍高复杂度；SVR/线性模型较宽泛探索。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_clin_fup_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.94 -> Test 0.50, 中等过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_clin", 100, 1500, 50), # 树数量通用范围，依赖早停
            "max_depth": hp.quniform("max_depth_rf_reg_desc_clin", 8, 20, 1),     # 大型数据集/中等过拟合: 上限高于默认 16，允许探索更深
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_clin", 2, 30, 1), # 下限 >= Default (2)，探索更大值控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_clin", 1, 25, 1),  # 下限 >= Default (1)，探索更大值控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_clin", ['sqrt', 'log2', 0.5, 0.7, 1.0]), # 保持探索不同特征比例
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.50, 明显过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_clin", 100, 2000, 50), # 树数量上限提高，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_clin", 4, 10, 1),     # 明显过拟合/大型数据集: 上限设为低于默认 6，控制复杂度
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_clin", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_clin", 0.6, 1.0), # 通用范围
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_clin", 0.6, 1.0), # 通用范围
            'gamma': hp.uniform("gamma_xgb_reg_desc_clin", 0, 5.0), # 过拟合: 下限 >= Default (0)，探索更大 gamma 增强正则
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_clin", np.log(1e-4), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_clin", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.87 -> Test 0.52, 较好表现) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_clin", np.log(0.001), np.log(10000)), # 较好表现: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_clin", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_clin', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_clin', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_clin', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_clin', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_clin', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.90 -> Test 0.54, 较好表现, 轻微过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_clin', 100, 2000, 50), # 迭代次数上限提高，依赖早停
            'depth': hp.quniform('depth_cat_reg_desc_clin', 4, 10, 1), # 轻微过拟合/大型数据集: 上限设为常见 GPU 默认 8-10
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_clin', np.log(3.0), np.log(30)), # 对数尺度，下限 >= Default (3.0)，探索更强正则化
            'learning_rate': hp.loguniform('lr_cat_reg_desc_clin', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_clin', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in目标函数
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.69 -> Test 0.34, 表现一般) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_clin', np.log(1e-5), np.log(10000)), # 表现一般: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_clin', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.03, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_clin', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_clin', ['cd']), # 提高迭代次数上限
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_clin', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.64 -> Test 0.24, 中等过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_clin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_clin", 6, 18, 1), # 考虑指纹维度，上限相对 Descriptors 稍保守
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_clin", 2, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_clin", 1, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_clin", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.95 -> Test 0.21, 明显过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_clin", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_clin", 3, 8, 1), # 明显过拟合/指纹维度高: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_clin", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_clin", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_clin", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_clin", 0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_clin", np.log(1e-4), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_clin", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.90 -> Test 0.30, 尚可表现) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_clin", np.log(0.001), np.log(10000)), # 较好表现: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_morgan_clin", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_clin', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_clin', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_morgan_clin', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_clin', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.77 -> Test 0.23, 中等过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_clin', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_clin', 4, 8, 1), # 中等过拟合/指纹维度高: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_clin', np.log(3.0), np.log(30)), # 对数尺度，下限 >= Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_clin', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_clin', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.85 -> Test -0.59, 表现差/无效) ---
        # Default: alpha=1.0
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_clin', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.03, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_clin', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_morgan_clin', ['cd']), # 提高迭代次数上限
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.69 -> Test 0.29, 中等过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_clin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_clin", 8, 20, 1), # 大型数据集/中等过拟合: 上限高于常见 GPU 默认 8
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_clin", 2, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_clin", 1, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_clin", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.95 -> Test 0.32, 明显过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_clin", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_clin", 4, 10, 1), # 明显过拟合: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_clin", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_clin", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_clin", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_clin", 0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_clin", np.log(1e-4), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_clin", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.91 -> Test 0.27, 尚可表现) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_clin", np.log(0.001), np.log(10000)), # 较好表现: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_clin", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_clin', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_clin', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_morgan_c_clin', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_clin', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_clin', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.79 -> Test 0.36, 较好表现, 轻微过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_clin', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_clin', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_clin', np.log(1e-2), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_clin', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_clin', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.89 -> Test -1.86, 表现差/无效) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_clin', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_clin', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.03, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_clin", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_clin", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_clin', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_morgan_c_clin', ['cd']), # 提高迭代次数上限
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_clin', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.89 -> Test 0.31, 中等过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_clin", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_clin", 5, 16, 1), # 中等过拟合: 上限 <= Default (16)
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_clin", 2, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_clin", 1, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_clin", ['sqrt', 'log2', 0.5, 0.7, 1.0]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.97 -> Test 0.24, 明显过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_clin", 100, 2000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_clin", 3, 8, 1), # 明显过拟合: 上限低于默认 6，稍放宽到 8
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_clin", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_clin", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_clin", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_clin", 0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_clin", np.log(1e-4), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_clin", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.86 -> Test 0.33, 尚可表现) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_clin", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_clin", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_clin', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_clin', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_maccs_clin', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_clin', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.81 -> Test 0.38, 较好表现, 轻微过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_clin', 100, 2000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_clin', 4, 10, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_clin', np.log(1e-2), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_clin', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_clin', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.56 -> Test 0.29, 表现一般) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_clin', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.03, 严重欠拟合/无效) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_clin', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_maccs_clin', ['cd']),
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是针对 clin_fup_R_cleaned 数据集的超参数搜索空间

# HYPER_PARAMS_IC50_R_cleaned
# 针对数据集: IC50_R_cleaned (样本数量: 1316)
# 任务类型: 回归
# 整体策略要点: 中型数据集，基线严重过拟合。树模型强力控制过拟合；SVR/线性模型放宽正则化探索。策略与 PPARg 类似。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_IC50_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.92 -> Test -0.44, 严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_IC50", 100, 1000, 50), # 中型数据集，树数量上限适中
            "max_depth": hp.quniform("max_depth_rf_reg_desc_IC50", 5, 12, 1),     # 严重过拟合/中型数据集: 上限设为低于默认 16，控制复杂度
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_IC50", 5, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_IC50", 3, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_IC50", ['sqrt', 'log2', 0.5, 0.7]), # 探索部分特征
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.96 -> Test -0.76, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_IC50", 100, 1500, 50), # 树数量上限提高，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_IC50", 3, 8, 1),     # 严重过拟合/中型数据集: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_IC50", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_IC50", 0.6, 1.0), # 通用范围
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_IC50", 0.6, 1.0), # 通用范围
            'gamma': hp.uniform("gamma_xgb_reg_desc_IC50", 0.1, 5.0), # 过拟合: 下限高于 Default (0)，探索更大 gamma 增强正则
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_IC50", np.log(1e-3), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_IC50", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.81 -> Test -0.70, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_IC50", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_IC50", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_IC50', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_IC50', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_IC50', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_IC50', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_IC50', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.90 -> Test -0.37, 严重过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_IC50', 100, 1500, 50), # 迭代次数上限适中，依赖早停
            'depth': hp.quniform('depth_cat_reg_desc_IC50', 4, 8, 1), # 严重过拟合/中型数据集: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_IC50', np.log(1.0), np.log(30)), # 对数尺度，下限高于 Default (3.0)，探索更强正则化
            'learning_rate': hp.loguniform('lr_cat_reg_desc_IC50', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_IC50', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in目标函数
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.76 -> Test -1.02, 表现差) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_IC50', np.log(1e-5), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_IC50', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -1.01, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_IC50', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_IC50', ['cd']), # 提高迭代次数上限
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_IC50', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.85 -> Test -0.11, 严重过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_IC50", 100, 1000, 50), # 树数量上限适中
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_IC50", 5, 10, 1), # 严重过拟合/指纹维度高: 上限设为远低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_IC50", 5, 30, 1), # 提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_IC50", 3, 25, 1),  # 提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_morgan_IC50", ['sqrt', 'log2', 0.5]), # 探索部分特征
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.93 -> Test 0.02, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_IC50", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_IC50", 3, 6, 1), # 严重过拟合/指纹维度高: 上限设为默认 6，不再放宽
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_IC50", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_IC50", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_IC50", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_IC50", 0.1, 5.0), # 过拟合: 下限高于 Default (0)
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_IC50", np.log(1e-3), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_IC50", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.84 -> Test -0.13, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_IC50", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_morgan_IC50", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_IC50', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_IC50', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_morgan_IC50', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_IC50', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.84 -> Test 0.006, 严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_IC50', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_IC50', 4, 8, 1), # 严重过拟合/指纹维度高: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_IC50', np.log(1.0), np.log(30)), # 对数尺度，下限高于 Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_IC50', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_IC50', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.89 -> Test -0.53, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_IC50', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -1.01, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_IC50', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_morgan_IC50', ['cd']), # 提高迭代次数上限
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.87 -> Test -0.17, 严重过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_IC50", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_IC50", 5, 12, 1), # 严重过拟合/中型数据集: 上限设为低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_IC50", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_IC50", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_IC50", ['sqrt', 'log2', 0.5, 0.7]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.94 -> Test -0.0007, 严重过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_IC50", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_IC50", 3, 8, 1), # 严重过拟合: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_IC50", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_IC50", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_IC50", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_IC50", 0.1, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_IC50", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_IC50", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.86 -> Test -0.29, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_IC50", np.log(0.001), np.log(10000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_IC50", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_IC50', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_IC50', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_IC50', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_IC50', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_IC50', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.85 -> Test -0.05, 严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_IC50', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_IC50', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_IC50', np.log(1.0), np.log(30)), # 对数尺度，下限高于 Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_IC50', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_IC50', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.91 -> Test -7.01, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_IC50', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_IC50', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -1.01, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_IC50", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_IC50", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_IC50', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_morgan_c_IC50', ['cd']), # 提高迭代次数上限
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_IC50', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.80 -> Test -0.28, 严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_IC50", 100, 1000, 50),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_IC50", 5, 12, 1), # 严重过拟合: 上限低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_IC50", 5, 30, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_IC50", 3, 25, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_IC50", ['sqrt', 'log2', 0.5, 0.7]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.88 -> Test -0.24, 严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_IC50", 100, 1500, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_IC50", 3, 6, 1), # 严重过拟合: 上限设为默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_IC50", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_IC50", 0.6, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_IC50", 0.6, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_IC50", 0.1, 5.0), # 过拟合: 下限高于 Default (0)
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_IC50", np.log(1e-3), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_IC50", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.71 -> Test -0.30, 表现差) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_IC50", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_maccs_IC50", np.log(1e-6), np.log(1.0)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_IC50', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_IC50', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_maccs_IC50', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_IC50', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.74 -> Test -0.33, 严重过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_IC50', 100, 1500, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_IC50', 4, 8, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_IC50', np.log(1.0), np.log(30)), # 下限高于 Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_IC50', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_IC50', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.65 -> Test -0.78, 表现差) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_IC50', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -1.01, 严重欠拟合/无效) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_IC50', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_maccs_IC50', ['cd']),
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是针对 IC50_R_cleaned 数据集的超参数搜索空间

# HYPER_PARAMS_pkd_R_cleaned
# 针对数据集: pkd_R_cleaned (样本数量: 419)
# 任务类型: 回归
# 整体策略要点: 小型数据集，基线非常严重过拟合。树模型最强力控制过拟合；SVR/线性模型放宽正则化探索。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_pkd_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.92 -> Test 0.25, 非常严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_pkd", 50, 500, 25), # 树数量上限降低
            "max_depth": hp.quniform("max_depth_rf_reg_desc_pkd", 3, 8, 1),     # 非常严重过拟合/小型数据集: 上限设为远低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_pkd", 10, 40, 1), # 显著提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_pkd", 5, 30, 1),  # 显著提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_pkd", ['sqrt', 0.3, 0.5]), # 探索更少特征
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.97 -> Test 0.16, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_pkd", 50, 1000, 50), # 树数量上限适中，依赖早停
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_pkd", 2, 6, 1),     # 非常严重过拟合/小型数据集: 上限设为默认 6，不再放宽
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_pkd", np.log(0.005), np.log(0.3)), # 对数尺度，通用范围
            'subsample': hp.uniform("subsample_xgb_reg_desc_pkd", 0.7, 1.0), # 稍微提高下限
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_pkd", 0.7, 1.0), # 稍微提高下限
            'gamma': hp.uniform("gamma_xgb_reg_desc_pkd", 0.5, 5.0), # 过拟合: 下限显著高于 Default (0)
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_pkd", np.log(1e-2), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_pkd", np.log(1), np.log(20)), # 对数尺度，下限 >= Default (1)
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.77 -> Test 0.18, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_pkd", np.log(0.001), np.log(10000)), # 表现差: 宽泛对数尺度探索 C
            "gamma": hp.loguniform("gamma_svr_reg_desc_pkd", np.log(1e-6), np.log(1.0)), # 对数尺度，通用范围探索 gamma
            'epsilon': hp.uniform('epsilon_svr_reg_desc_pkd', 0.01, 0.5), # SVR 特有参数，通用范围
            'kernel': hp.choice('kernel_svr_reg_desc_pkd', ['rbf', 'linear', 'poly', 'sigmoid']), # 探索不同核函数
            'degree': hp.quniform('degree_svr_reg_desc_pkd', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_pkd', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_pkd', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.94 -> Test 0.31, 非常严重过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_pkd', 50, 1000, 50), # 迭代次数上限降低
            'depth': hp.quniform('depth_cat_reg_desc_pkd', 3, 7, 1), # 非常严重过拟合/小型数据集: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_pkd', np.log(5.0), np.log(30)), # 对数尺度，显著高于 Default (3.0)，探索更强正则化
            'learning_rate': hp.loguniform('lr_cat_reg_desc_pkd', np.log(0.005), np.log(0.2)), # 对数尺度，通用范围
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_pkd', 0, 2.0), # 通用范围
             # task_type='GPU' fixed in目标函数
             # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.88 -> Test -0.73, 表现差) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_pkd', np.log(1e-5), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_pkd', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.50, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_pkd', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_pkd', ['cd']), # 提高迭代次数上限
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_pkd', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.83 -> Test 0.16, 非常严重过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_pkd", 50, 500, 25),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_pkd", 4, 9, 1), # 非常严重过拟合/指纹维度高: 上限设为远低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_pkd", 10, 40, 1), # 显著提高下限
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_pkd", 5, 30, 1),  # 显著提高下限
            "max_features": hp.choice("max_features_rf_reg_morgan_pkd", ['sqrt', 0.3, 0.5]),
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.96 -> Test 0.14, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_pkd", 50, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_pkd", 2, 5, 1), # 非常严重过拟合/指纹维度高: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_pkd", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_pkd", 0.7, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_pkd", 0.7, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_pkd", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_pkd", np.log(1e-2), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_pkd", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.78 -> Test 0.24, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_pkd", np.log(0.001), np.log(1000)), # 表现差/小型数据集: C 上限稍保守
            "gamma": hp.loguniform("gamma_svr_reg_morgan_pkd", np.log(1e-6), np.log(0.5)), # Gamma 上限稍保守
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_pkd', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_pkd', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_pkd', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_pkd', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.86 -> Test 0.21, 非常严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_pkd', 50, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_pkd', 3, 7, 1), # 非常严重过拟合/小型数据集: 上限设为低于常见 GPU 默认 8
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_pkd', np.log(5.0), np.log(30)), # 对数尺度，显著高于 Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_pkd', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_pkd', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.93 -> Test 0.31, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_pkd', np.log(1e-6), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.50, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_pkd', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_morgan_pkd', ['cd']),
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.86 -> Test 0.18, 非常严重过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_pkd", 50, 500, 25),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_pkd", 4, 9, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_pkd", 10, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_pkd", 5, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_pkd", ['sqrt', 0.3, 0.5]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.97 -> Test -0.04, 非常严重过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_pkd", 50, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_pkd", 2, 5, 1), # 非常严重过拟合: 上限低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_pkd", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_pkd", 0.7, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_pkd", 0.7, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_pkd", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_pkd", np.log(1e-2), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_pkd", np.log(1), np.log(20)),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.81 -> Test 0.01, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_pkd", np.log(0.001), np.log(1000)), # 表现差/小型数据集: C 上限稍保守
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_pkd", np.log(1e-6), np.log(0.5)), # Gamma 上限稍保守
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_pkd', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_pkd', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_pkd', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_pkd', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_pkd', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.88 -> Test 0.27, 非常严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_pkd', 50, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_pkd', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_pkd', np.log(5.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_pkd', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_pkd', 0, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.97 -> Test -0.16, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_pkd', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_pkd', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.50, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_pkd", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_pkd", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_pkd', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_pkd', ['cd']),
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_pkd', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.78 -> Test 0.10, 非常严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_pkd", 50, 500, 25),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_pkd", 4, 9, 1), # 非常严重过拟合: 上限设为远低于默认 16
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_pkd", 10, 40, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_pkd", 5, 30, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_pkd", ['sqrt', 0.3, 0.5]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.90 -> Test -0.25, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_pkd", 50, 1000, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_pkd", 2, 5, 1), # 非常严重过拟合: 上限设为低于默认 6
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_pkd", np.log(0.005), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_pkd", 0.7, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_pkd", 0.7, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_pkd", 0.5, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_pkd", np.log(1e-2), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_pkd", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.63 -> Test 0.07, 表现差) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_pkd", np.log(0.001), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_pkd", np.log(1e-6), np.log(0.5)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_pkd', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_pkd', ['rbf', 'linear', 'poly', 'sigmoid']),
            'degree': hp.quniform('degree_svr_reg_maccs_pkd', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_pkd', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.77 -> Test 0.15, 非常严重过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_pkd', 50, 1000, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_pkd', 3, 7, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_pkd', np.log(5.0), np.log(30)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_pkd', np.log(0.005), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_pkd', 0, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.65 -> Test -0.07, 表现差) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_pkd', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.50, 严重欠拟合/无效) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_pkd', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_maccs_pkd', ['cd']),
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是针对 pkd_R_cleaned 数据集的超参数搜索空间

# HYPER_PARAMS_fubrain_R_cleaned
# 针对数据集: fubrain_R_cleaned (样本数量: 253)
# 任务类型: 回归
# 整体策略要点: 小型数据集，基线非常严重过拟合。树模型最强力控制过拟合；SVR/线性模型放宽正则化探索。策略与 pkd 类似，但可能更严格。
# 遵循 Version A 结构：featuring -> model -> params

HYPER_PARAMS_fubrain_R_cleaned = {

    # === 分子描述符 ('Molecular_Descriptors') 特征 ===
    'Molecular_Descriptors': {

        # --- RandomForestRegressor 模型参数 (基线: Train 0.93 -> Test 0.48, 非常严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_desc_fubrain", 50, 400, 25), # 树数量上限降低
            "max_depth": hp.quniform("max_depth_rf_reg_desc_fubrain", 3, 7, 1),     # 非常严重过拟合/最小数据集: 上限设为极低
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_desc_fubrain", 15, 50, 1), # 显著提高下限控制复杂度
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_desc_fubrain", 10, 40, 1),  # 显著提高下限控制复杂度
            "max_features": hp.choice("max_features_rf_reg_desc_fubrain", ['sqrt', 0.3]), # 探索更少特征
            # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.57, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_desc_fubrain", 50, 800, 50), # 树数量上限降低
            "max_depth": hp.quniform("max_depth_xgb_reg_desc_fubrain", 2, 4, 1),     # 非常严重过拟合/最小数据集: 上限设为极低
            "learning_rate": hp.loguniform("lr_xgb_reg_desc_fubrain", np.log(0.01), np.log(0.3)), # 对数尺度，稍微提高下限
            'subsample': hp.uniform("subsample_xgb_reg_desc_fubrain", 0.8, 1.0), # 提高下限
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_desc_fubrain", 0.8, 1.0), # 提高下限
            'gamma': hp.uniform("gamma_xgb_reg_desc_fubrain", 1.0, 5.0), # 过拟合: 下限显著高于 Default (0)
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_desc_fubrain", np.log(1e-1), np.log(20)), # 对数尺度，探索更强正则化
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_desc_fubrain", np.log(1), np.log(20)),
             # 固定 GPU 在目标函数中
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.88 -> Test 0.53, 表现差) ---
        # Default: C=1.0, gamma='scale'
        "SVR": {
            "C": hp.loguniform("C_svr_reg_desc_fubrain", np.log(0.001), np.log(1000)), # 表现差/小型数据集: C 上限保守
            "gamma": hp.loguniform("gamma_svr_reg_desc_fubrain", np.log(1e-5), np.log(0.5)), # Gamma 上限保守
            'epsilon': hp.uniform('epsilon_svr_reg_desc_fubrain', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_desc_fubrain', ['rbf', 'linear']), # 中小型数据集，可能线性核更鲁棒
            'degree': hp.quniform('degree_svr_reg_desc_fubrain', 2, 5, 1), # 对 poly 核相关 (目标函数中条件使用)
            'coef0': hp.uniform('coef0_svr_reg_desc_fubrain', -1.0, 1.0), # 对 poly/sigmoid 核相关 (目标函数中条件使用)
            # 描述符需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_desc_fubrain', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.99 -> Test 0.56, 非常严重过拟合) ---
        # Default: depth=6/8, l2_leaf_reg=3.0
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_desc_fubrain', 50, 800, 50),
            'depth': hp.quniform('depth_cat_reg_desc_fubrain', 2, 5, 1), # 非常严重过拟合/小型数据集: 上限设为极低
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_desc_fubrain', np.log(10.0), np.log(50)), # 对数尺度，显著高于 Default (3.0)
            'learning_rate': hp.loguniform('lr_cat_reg_desc_fubrain', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_desc_fubrain', 0.5, 2.0), # 稍微提高下限
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.98 -> Test 0.03, 表现差) ---
        # Default: alpha=1.0
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_desc_fubrain', np.log(1e-5), np.log(10000)), # 表现差: 宽泛对数尺度探索 alpha
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 描述符需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_desc_fubrain', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.04, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_desc_fubrain', np.log(1e-7), np.log(0.1)), # 严重欠拟合: 探索极小 alpha，上限远小于 Default (1.0)
            'solver': hp.choice('solver_lasso_reg_desc_fubrain', ['cd']),
            # 描述符需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_desc_fubrain', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

    # === Morgan 指纹 (Binary) ('Morgan') 特征 ===
    'Morgan': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.81 -> Test 0.12, 非常严重过拟合) ---
         # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
         "RandomForestRegressor": {
            "radius": hp.quniform("radius_rf_reg_morgan_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_fubrain", 50, 400, 25),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_fubrain", 3, 7, 1), # 非常严重过拟合/指纹维度高/最小数据集: 上限设为极低
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_fubrain", 15, 50, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_fubrain", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_fubrain", ['sqrt', 0.3]),
             # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.19, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "radius": hp.quniform("radius_xgb_reg_morgan_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_fubrain", 50, 800, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_fubrain", 2, 4, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_fubrain", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_fubrain", 0.8, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_fubrain", 0.8, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_fubrain", 1.0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_fubrain", np.log(1e-1), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_fubrain", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.87 -> Test 0.25, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_fubrain", np.log(0.001), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_fubrain", np.log(1e-5), np.log(0.5)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_fubrain', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_fubrain', ['rbf', 'linear']),
            'degree': hp.quniform('degree_svr_reg_morgan_fubrain', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_fubrain', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.94 -> Test 0.30, 非常严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_fubrain', 50, 800, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_fubrain', 2, 5, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_fubrain', np.log(10.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_fubrain', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_fubrain', 0.5, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.99 -> Test 0.25, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_fubrain', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.26 -> Test -0.04, 严重欠拟合/无效) ---
        # Default: alpha=1.0, max_iter=1000
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_fubrain', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_morgan_fubrain', ['cd']),
            # Scaler 不包含 (Binary)
        }
    },

     # === Morgan 指纹 (Count) ('Morgan_count') 特征 ===
    'Morgan_count': {
         # --- RandomForestRegressor 模型参数 (基线: Train 0.84 -> Test 0.17, 非常严重过拟合) ---
         "RandomForestRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_rf_reg_morgan_c_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_rf_reg_morgan_c_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_rf_reg_morgan_c_fubrain", 50, 400, 25),
            "max_depth": hp.quniform("max_depth_rf_reg_morgan_c_fubrain", 3, 7, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_morgan_c_fubrain", 15, 50, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_morgan_c_fubrain", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_reg_morgan_c_fubrain", ['sqrt', 0.3]),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.99 -> Test 0.39, 非常严重过拟合) ---
        "XGBRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_xgb_reg_morgan_c_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_xgb_reg_morgan_c_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "n_estimators": hp.quniform("n_est_xgb_reg_morgan_c_fubrain", 50, 800, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_morgan_c_fubrain", 2, 4, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_morgan_c_fubrain", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_morgan_c_fubrain", 0.8, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_morgan_c_fubrain", 0.8, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_morgan_c_fubrain", 1.0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_morgan_c_fubrain", np.log(1e-1), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_morgan_c_fubrain", np.log(1), np.log(20)),
             # Scaler 不包含 (树模型不敏感)
        },

        # --- SVR 模型参数 (基线: Train 0.87 -> Test 0.13, 表现差) ---
        "SVR": {
             # 指纹参数
            "radius": hp.quniform("radius_svr_reg_morgan_c_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_svr_reg_morgan_c_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            "C": hp.loguniform("C_svr_reg_morgan_c_fubrain", np.log(0.001), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_morgan_c_fubrain", np.log(1e-5), np.log(0.5)),
            'epsilon': hp.uniform('epsilon_svr_reg_morgan_c_fubrain', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_morgan_c_fubrain', ['rbf', 'linear']),
            'degree': hp.quniform('degree_svr_reg_morgan_c_fubrain', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_morgan_c_fubrain', -1.0, 1.0),
            # 计数指纹需要缩放，SVR 需要缩放
            'scaler': hp.choice('scaler_svr_reg_morgan_c_fubrain', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.96 -> Test 0.40, 非常严重过拟合) ---
        "CatBoostRegressor": {
             # 指纹参数
            "radius": hp.quniform("radius_cat_reg_morgan_c_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_cat_reg_morgan_c_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'iterations': hp.quniform('iter_cat_reg_morgan_c_fubrain', 50, 800, 50),
            'depth': hp.quniform('depth_cat_reg_morgan_c_fubrain', 2, 5, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_morgan_c_fubrain', np.log(10.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_morgan_c_fubrain', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_morgan_c_fubrain', 0.5, 2.0),
            # Scaler 不包含 (树模型不敏感)
        },

        # --- Ridge 模型参数 (基线: Train 0.99 -> Test 0.31, 表现差) ---
        "Ridge": {
             # 指纹参数
            "radius": hp.quniform("radius_ridge_reg_morgan_c_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_ridge_reg_morgan_c_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_ridge_reg_morgan_c_fubrain', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # 计数指纹需要缩放，Ridge 需要缩放
            'scaler': hp.choice('scaler_ridge_reg_morgan_c_fubrain', ['standard', 'minmax', 'maxabs', 'robust'])
        },

        # --- Lasso 模型参数 (基线: Train 0.26 -> Test -0.04, 严重欠拟合/无效) ---
        "Lasso": {
             # 指纹参数
            "radius": hp.quniform("radius_lasso_reg_morgan_c_fubrain", 1, 5, 1), # 固定范围
            "length": hp.quniform("length_lasso_reg_morgan_c_fubrain", 100, 5000, 100), # 固定范围 (目标函数中动态限制)
            # 模型参数
            'alpha': hp.loguniform('alpha_lasso_reg_morgan_c_fubrain', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_morgan_c_fubrain', ['cd']),
            # 计数指纹需要缩放，Lasso 需要缩放
            'scaler': hp.choice('scaler_lasso_reg_morgan_c_fubrain', ['standard', 'minmax', 'maxabs', 'robust'])
        }
    },

     # === MACCS Keys ('MACCS') 特征 ===
    'MACCS': {
        # --- RandomForestRegressor 模型参数 (基线: Train 0.87 -> Test 0.30, 非常严重过拟合) ---
        # Default: n_estimators=100, max_depth=16, min_samples_leaf=1, min_samples_split=2
        "RandomForestRegressor": {
            "n_estimators": hp.quniform("n_est_rf_reg_maccs_fubrain", 50, 400, 25),
            "max_depth": hp.quniform("max_depth_rf_reg_maccs_fubrain", 4, 9, 1),
            "min_samples_split": hp.quniform("min_samples_split_rf_reg_maccs_fubrain", 15, 50, 1),
            'min_samples_leaf': hp.quniform("min_samples_leaf_rf_reg_maccs_fubrain", 10, 40, 1),
            "max_features": hp.choice("max_features_rf_reg_maccs_fubrain", ['sqrt', 0.3]),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- XGBRegressor 模型参数 (基线: Train 0.98 -> Test 0.54, 非常严重过拟合) ---
        # Default: max_depth=6, gamma=0, reg_alpha=0, reg_lambda=1
        "XGBRegressor": {
            "n_estimators": hp.quniform("n_est_xgb_reg_maccs_fubrain", 50, 800, 50),
            "max_depth": hp.quniform("max_depth_xgb_reg_maccs_fubrain", 2, 5, 1),
            "learning_rate": hp.loguniform("lr_xgb_reg_maccs_fubrain", np.log(0.01), np.log(0.3)),
            'subsample': hp.uniform("subsample_xgb_reg_maccs_fubrain", 0.8, 1.0),
            'colsample_bytree': hp.uniform("colsample_bytree_xgb_reg_maccs_fubrain", 0.8, 1.0),
            'gamma': hp.uniform("gamma_xgb_reg_maccs_fubrain", 1.0, 5.0),
            "reg_alpha": hp.loguniform("reg_alpha_xgb_reg_maccs_fubrain", np.log(1e-1), np.log(20)),
            "reg_lambda": hp.loguniform("reg_lambda_xgb_reg_maccs_fubrain", np.log(1), np.log(20)),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- SVR 模型参数 (基线: Train 0.85 -> Test 0.35, 表现差) ---
        "SVR": {
            "C": hp.loguniform("C_svr_reg_maccs_fubrain", np.log(0.001), np.log(1000)),
            "gamma": hp.loguniform("gamma_svr_reg_maccs_fubrain", np.log(1e-5), np.log(0.5)),
            'epsilon': hp.uniform('epsilon_svr_reg_maccs_fubrain', 0.01, 0.5),
            'kernel': hp.choice('kernel_svr_reg_maccs_fubrain', ['rbf', 'linear']),
            'degree': hp.quniform('degree_svr_reg_maccs_fubrain', 2, 5, 1),
            'coef0': hp.uniform('coef0_svr_reg_maccs_fubrain', -1.0, 1.0),
            # Scaler 不包含 (Binary)
        },

        # --- CatBoostRegressor 模型参数 (基线: Train 0.93 -> Test 0.49, 非常严重过拟合) ---
        "CatBoostRegressor": {
            'iterations': hp.quniform('iter_cat_reg_maccs_fubrain', 50, 800, 50),
            'depth': hp.quniform('depth_cat_reg_maccs_fubrain', 2, 5, 1),
            'l2_leaf_reg': hp.loguniform('l2_cat_reg_maccs_fubrain', np.log(10.0), np.log(50)),
            'learning_rate': hp.loguniform('lr_cat_reg_maccs_fubrain', np.log(0.01), np.log(0.2)),
            'bagging_temperature': hp.uniform('bag_temp_cat_reg_maccs_fubrain', 0.5, 2.0),
            # Scaler 不包含 (Binary + 树模型)
        },

        # --- Ridge 模型参数 (基线: Train 0.81 -> Test 0.51, 表现差) ---
        "Ridge": {
            'alpha': hp.loguniform('alpha_ridge_reg_maccs_fubrain', np.log(1e-6), np.log(10000)),
            'solver': hp.choice('solver_ridge_reg_sol', ['svd', 'lsqr', 'sparse_cg']),
            # Scaler 不包含 (Binary)
        },

        # --- Lasso 模型参数 (基线: Train 0.00 -> Test -0.04, 严重欠拟合/无效) ---
        "Lasso": {
            'alpha': hp.loguniform('alpha_lasso_reg_maccs_fubrain', np.log(1e-7), np.log(0.1)),
            'solver': hp.choice('solver_lasso_reg_maccs_fubrain', ['cd']),
            # Scaler 不包含 (Binary)
        }
    }
}
# ==========================================================================
# 以上是针对 fubrain_R_cleaned 数据集的超参数搜索空间

HYPER_PARAMS_GNN_GRAPH = {
    # === GNN 图神经网络模型超参数 === 
    "Graph" : {
      "GNN":  {'hidden_size': hp.quniform('hidden_size',16, 1024, 16),
        'num_gnn_layers': hp.choice('num_gnn_layers',[1, 2, 3,]),
        'lr':hp.loguniform('lr', np.log(0.0005), np.log(0.01)),
        'drop_rate': hp.quniform('drop_rate', 0, 0.5, 0.1),
        'weight_decay': hp.choice('weight_decay',[1e-06,1e-05, 1e-04, 1e-03,1e-02])
        },
      "GCN":  {'hidden_size': hp.quniform('hidden_size',16, 1024, 16),
        'num_gnn_layers': hp.choice('num_gnn_layers',[1, 2, 3,]),
        'lr':hp.loguniform('lr', np.log(0.0005), np.log(0.01)),
        'drop_rate': hp.quniform('drop_rate', 0, 0.5, 0.1),
        'weight_decay': hp.choice('weight_decay',[1e-06,1e-05, 1e-04, 1e-03,1e-02])
        }
    }
    }


def get_gnn_space(data_size):
    # 根据 data_size 动态调整范围
    if data_size < 1000:
        hidden_max = 256
        layers_choices = [1, 2]
        drop_max = 0.5
    elif data_size < 5000:
        hidden_max = 512
        layers_choices = [1, 2, 3]
        drop_max = 0.5
    else:
        hidden_max = 512  # 将 1024 降到 512
        layers_choices = [2, 3, 4] # 1024*4 会让常规GPU瞬间罢工，512*4 是较安全的极限
        drop_max = 0.4

    # 必须返回嵌套字典
    return {
        "Graph": {
            "GNN": {
                'hidden_size': hp.quniform('hidden_size', 16, hidden_max, 16),
                'num_gnn_layers': hp.choice('num_gnn_layers', layers_choices),
                'lr': hp.loguniform('lr', np.log(0.0001), np.log(0.01)),
                'drop_rate': hp.quniform('drop_rate', 0, drop_max, 0.1),
                'weight_decay': hp.choice('weight_decay', [1e-6, 1e-5, 1e-4, 1e-3])
            },
            "GCN": {
                # 可以完全相同，也可以单独调整
                'hidden_size': hp.quniform('hidden_size', 16, hidden_max, 16),
                'num_gnn_layers': hp.choice('num_gnn_layers', layers_choices),
                'lr': hp.loguniform('lr', np.log(0.0001), np.log(0.01)),
                'drop_rate': hp.quniform('drop_rate', 0, drop_max, 0.1),
                'weight_decay': hp.choice('weight_decay', [1e-6, 1e-5, 1e-4, 1e-3])
            }
        }
    }