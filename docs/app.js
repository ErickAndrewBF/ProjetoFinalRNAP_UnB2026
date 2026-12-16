/* =========================================================
   C × NCD — Apresentação interativa (PPGI/UnB · RNAP 2026/2)
   Todos os números vêm EXCLUSIVAMENTE de:
     outputs/Q1_Flies_Consolidated/consolidated_best_per_exp.csv  (BEST)
     outputs/Q1_Flies_Consolidated/consolidated_top3_ncd_per_exp.csv (TOP3)
   O bloco de dados abaixo é regenerado por scripts/build_presentation_assets.py
   ========================================================= */
/*__DATA_START__*/
// Gerado automaticamente por scripts/build_presentation_assets.py — NÃO editar à mão.
const BEST = [{ "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Pretrained", "sampling": "mst", "size": "nano", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 100.0, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Pretrained", "sampling": "mst", "size": "nano", "method": "CxKNN", "run_name": "K1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 100.0, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Pretrained", "sampling": "mst", "size": "nano", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 100.0, "acc_af": 100.0, "acc_cc": 100.0, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": 3.23, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Pretrained", "sampling": "mst", "size": "pico", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 100.0, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Pretrained", "sampling": "mst", "size": "pico", "method": "CxKNN", "run_name": "K1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 100.0, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Pretrained", "sampling": "mst", "size": "pico", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 100.0, "acc_af": 100.0, "acc_cc": 100.0, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": 3.25, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Pretrained", "sampling": "none", "size": "pico", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 100.0, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Pretrained", "sampling": "none", "size": "pico", "method": "CxKNN", "run_name": "K1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 100.0, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Pretrained", "sampling": "none", "size": "pico", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 100.0, "acc_af": 100.0, "acc_cc": 100.0, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": 3.39, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "nano", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 79.2929, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -6.0606, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "nano", "method": "CxKNN", "run_name": "K3", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 85.3535, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 6.0606, "delta_vs_knn": 0.0, "knn_seconds": 0.0067, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "nano", "method": "CxS_frozen", "run_name": "S_frozen_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 82.8283, "acc_af": 76.7123, "acc_cc": 100.0, "delta_vs_classifier": 3.5354, "delta_vs_knn": -2.5253, "knn_seconds": 0.0067, "pcnn_seconds": 3.42, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "nano", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 90.404, "acc_af": 87.6712, "acc_cc": 98.0769, "delta_vs_classifier": 11.1111, "delta_vs_knn": 5.0505, "knn_seconds": 0.0067, "pcnn_seconds": 3.25, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "nano", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax64_vecinos7_exp", "compressor": "snappy", "discretization": "sax64", "exp_mapping": "exp", "n_neighbors": 7.0, "calibrated_tau": 3.0166, "acc1": 82.8283, "acc_af": 78.7671, "acc_cc": 94.2308, "delta_vs_classifier": 3.5354, "delta_vs_knn": -2.5253, "knn_seconds": 0.0067, "pcnn_seconds": 0.07, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "pico", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 68.1818, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -20.202, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "pico", "method": "CxKNN", "run_name": "K1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 88.3838, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 20.202, "delta_vs_knn": 0.0, "knn_seconds": 0.0042, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "pico", "method": "CxS_frozen", "run_name": "S_frozen_vecinos5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 5.0, "calibrated_tau": null, "acc1": 72.2222, "acc_af": 62.3288, "acc_cc": 100.0, "delta_vs_classifier": 4.0404, "delta_vs_knn": -16.1616, "knn_seconds": 0.0042, "pcnn_seconds": 9.95, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "pico", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 91.4141, "acc_af": 88.3562, "acc_cc": 100.0, "delta_vs_classifier": 23.2323, "delta_vs_knn": 3.0303, "knn_seconds": 0.0042, "pcnn_seconds": 3.41, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "pico", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax32_vecinos7_exp", "compressor": "snappy", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 7.0, "calibrated_tau": 4.0012, "acc1": 78.7879, "acc_af": 72.6027, "acc_cc": 96.1538, "delta_vs_classifier": 10.6061, "delta_vs_knn": -9.596, "knn_seconds": 0.0042, "pcnn_seconds": 0.05, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "small", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 76.7677, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -8.0808, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "small", "method": "CxKNN", "run_name": "K5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 84.8485, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 8.0808, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "small", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 92.9293, "acc_af": 91.0959, "acc_cc": 98.0769, "delta_vs_classifier": 16.1616, "delta_vs_knn": 8.0808, "knn_seconds": null, "pcnn_seconds": 3.47, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 68.6869, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -17.6767, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxKNN", "run_name": "K5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 86.3636, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 17.6767, "delta_vs_knn": 0.0, "knn_seconds": 0.0042, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxS_frozen", "run_name": "S_frozen_vecinos5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 5.0, "calibrated_tau": null, "acc1": 77.2727, "acc_af": 69.1781, "acc_cc": 100.0, "delta_vs_classifier": 6.5657, "delta_vs_knn": -9.0909, "knn_seconds": 0.0042, "pcnn_seconds": 4.65, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos3", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 3.0, "calibrated_tau": null, "acc1": 96.4646, "acc_af": 95.2055, "acc_cc": 100.0, "delta_vs_classifier": 27.7778, "delta_vs_knn": 11.6162, "knn_seconds": 0.0042, "pcnn_seconds": 11.61, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_lzav_ncd_sax32_vecinos1_exp", "compressor": "lzav", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 4.3192, "acc1": 76.7677, "acc_af": 69.863, "acc_cc": 96.1538, "delta_vs_classifier": 6.0606, "delta_vs_knn": -9.596, "knn_seconds": 0.0042, "pcnn_seconds": 0.08, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 85.3535, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -5.0505, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "CxKNN", "run_name": "K5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 90.404, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 5.0505, "delta_vs_knn": 0.0, "knn_seconds": 0.0058, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "CxS_frozen", "run_name": "S_frozen_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 86.3636, "acc_af": 82.1918, "acc_cc": 98.0769, "delta_vs_classifier": 1.0101, "delta_vs_knn": -4.0404, "knn_seconds": 0.0058, "pcnn_seconds": 3.29, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "nano", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 86.3636, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -1.5152, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "nano", "method": "CxKNN", "run_name": "K3", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 87.8788, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 1.5152, "delta_vs_knn": 0.0, "knn_seconds": 0.0077, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "nano", "method": "CxS_frozen", "run_name": "S_frozen_vecinos5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 5.0, "calibrated_tau": null, "acc1": 87.3737, "acc_af": 84.2466, "acc_cc": 96.1538, "delta_vs_classifier": 1.0101, "delta_vs_knn": -0.5051, "knn_seconds": 0.0077, "pcnn_seconds": 4.8, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "nano", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos3", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 3.0, "calibrated_tau": null, "acc1": 93.4343, "acc_af": 91.7808, "acc_cc": 98.0769, "delta_vs_classifier": 7.0707, "delta_vs_knn": 5.5556, "knn_seconds": 0.0077, "pcnn_seconds": 4.09, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "nano", "method": "CxNCD", "run_name": "NCD_snappy_ncd_ternary3_vecinos1_exp", "compressor": "snappy", "discretization": "ternary3", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 88.3838, "acc_af": 86.3014, "acc_cc": 94.2308, "delta_vs_classifier": 2.0202, "delta_vs_knn": 0.5051, "knn_seconds": 0.0077, "pcnn_seconds": 0.04, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "pico", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 86.3636, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -3.5354, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "pico", "method": "CxKNN", "run_name": "K5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 89.899, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 3.5354, "delta_vs_knn": 0.0, "knn_seconds": 0.0065, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "pico", "method": "CxS_frozen", "run_name": "S_frozen_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 87.8788, "acc_af": 84.9315, "acc_cc": 96.1538, "delta_vs_classifier": 1.5152, "delta_vs_knn": -2.0202, "knn_seconds": 0.0065, "pcnn_seconds": 3.33, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "pico", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 95.4545, "acc_af": 93.8356, "acc_cc": 100.0, "delta_vs_classifier": 9.0909, "delta_vs_knn": 5.5556, "knn_seconds": 0.0065, "pcnn_seconds": 3.39, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "pico", "method": "CxNCD", "run_name": "NCD_snappy_ncd_uniform64_vecinos1_exp", "compressor": "snappy", "discretization": "uniform64", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 89.3939, "acc_af": 86.9863, "acc_cc": 96.1538, "delta_vs_classifier": 3.0303, "delta_vs_knn": -0.5051, "knn_seconds": 0.0065, "pcnn_seconds": 0.04, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "small", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 88.3838, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -0.5051, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "small", "method": "CxKNN", "run_name": "K10", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 88.8889, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.5051, "delta_vs_knn": 0.0, "knn_seconds": 0.0068, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "small", "method": "CxS_frozen", "run_name": "S_frozen_vecinos5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 5.0, "calibrated_tau": null, "acc1": 88.8889, "acc_af": 88.3562, "acc_cc": 90.3846, "delta_vs_classifier": 0.5051, "delta_vs_knn": 0.0, "knn_seconds": 0.0068, "pcnn_seconds": 5.12, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "small", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos3", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 3.0, "calibrated_tau": null, "acc1": 96.4646, "acc_af": 95.8904, "acc_cc": 98.0769, "delta_vs_classifier": 8.0808, "delta_vs_knn": 7.5758, "knn_seconds": 0.0068, "pcnn_seconds": 4.21, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "small", "method": "CxNCD", "run_name": "NCD_snappy_ncd_uniform64_vecinos7_exp", "compressor": "snappy", "discretization": "uniform64", "exp_mapping": "exp", "n_neighbors": 7.0, "calibrated_tau": 6.0, "acc1": 89.3939, "acc_af": 89.726, "acc_cc": 88.4615, "delta_vs_classifier": 1.0101, "delta_vs_knn": 0.5051, "knn_seconds": 0.0068, "pcnn_seconds": 0.14, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 84.3434, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -4.5455, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxKNN", "run_name": "K3", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 88.8889, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 4.5455, "delta_vs_knn": 0.0, "knn_seconds": 0.0058, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxS_frozen", "run_name": "S_frozen_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 85.3535, "acc_af": 81.5068, "acc_cc": 96.1538, "delta_vs_classifier": 1.0101, "delta_vs_knn": -3.5354, "knn_seconds": 0.0058, "pcnn_seconds": 3.14, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos3", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 3.0, "calibrated_tau": null, "acc1": 95.4545, "acc_af": 94.5205, "acc_cc": 98.0769, "delta_vs_classifier": 11.1111, "delta_vs_knn": 6.5657, "knn_seconds": 0.0058, "pcnn_seconds": 4.07, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax64_vecinos7_linear", "compressor": "snappy", "discretization": "sax64", "exp_mapping": "linear", "n_neighbors": 7.0, "calibrated_tau": 1.0, "acc1": 89.899, "acc_af": 90.411, "acc_cc": 88.4615, "delta_vs_classifier": 5.5556, "delta_vs_knn": 1.0101, "knn_seconds": 0.0058, "pcnn_seconds": 0.1, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 99.4949, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "CxKNN", "run_name": "K1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 99.4949, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": 0.0052, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "CxS_frozen", "run_name": "S_frozen_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 99.4949, "acc_af": 99.3151, "acc_cc": 100.0, "delta_vs_classifier": 2.0202, "delta_vs_knn": 0.0, "knn_seconds": 0.0057, "pcnn_seconds": 1.85, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 100.0, "acc_af": 100.0, "acc_cc": 100.0, "delta_vs_classifier": 0.5051, "delta_vs_knn": 0.5051, "knn_seconds": 0.0052, "pcnn_seconds": 1.92, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "CxNCD", "run_name": "NCD_zstd_ncd_sax16_vecinos1_exp", "compressor": "zstd", "discretization": "sax16", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 5.0694, "acc1": 99.4949, "acc_af": 99.3151, "acc_cc": 100.0, "delta_vs_classifier": 2.0202, "delta_vs_knn": 0.0, "knn_seconds": 0.0052, "pcnn_seconds": 0.05, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 99.4949, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "CxKNN", "run_name": "K1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 99.4949, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": 0.0059, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "CxS_frozen", "run_name": "S_frozen_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 99.4949, "acc_af": 99.3151, "acc_cc": 100.0, "delta_vs_classifier": 0.5051, "delta_vs_knn": 0.0, "knn_seconds": 0.0059, "pcnn_seconds": 1.79, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 100.0, "acc_af": 100.0, "acc_cc": 100.0, "delta_vs_classifier": 0.5051, "delta_vs_knn": 0.5051, "knn_seconds": 0.0059, "pcnn_seconds": 1.64, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "CxNCD", "run_name": "NCD_huff0_ncd_sax16_vecinos1_exp", "compressor": "huff0", "discretization": "sax16", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 99.4949, "acc_af": 99.3151, "acc_cc": 100.0, "delta_vs_classifier": 0.5051, "delta_vs_knn": 0.0, "knn_seconds": 0.0059, "pcnn_seconds": 0.05, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 77.2727, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -12.1212, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "CxKNN", "run_name": "K5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 89.3939, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 12.1212, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 98.4848, "acc_af": 98.6301, "acc_cc": 98.0769, "delta_vs_classifier": 21.2121, "delta_vs_knn": 9.0909, "knn_seconds": null, "pcnn_seconds": 2.7, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "small", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 81.8182, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -9.5959, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "small", "method": "CxKNN", "run_name": "K10", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 91.4141, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 9.5959, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "small", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 94.9495, "acc_af": 93.1507, "acc_cc": 100.0, "delta_vs_classifier": 13.1313, "delta_vs_knn": 3.5354, "knn_seconds": null, "pcnn_seconds": 2.63, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 72.2222, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": -14.1414, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxKNN", "run_name": "K1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 86.3636, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 14.1414, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxS_frozen", "run_name": "S_frozen_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 80.8081, "acc_af": 75.3425, "acc_cc": 96.1538, "delta_vs_classifier": 8.5859, "delta_vs_knn": -5.5556, "knn_seconds": null, "pcnn_seconds": 3.05, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 92.4242, "acc_af": 89.726, "acc_cc": 100.0, "delta_vs_classifier": 20.202, "delta_vs_knn": 6.0606, "knn_seconds": null, "pcnn_seconds": 2.51, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_snappy_ncd_uniform16_vecinos1_exp", "compressor": "snappy", "discretization": "uniform16", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 5.5872, "acc1": 81.8182, "acc_af": 78.0822, "acc_cc": 92.3077, "delta_vs_classifier": 9.596, "delta_vs_knn": -4.5455, "knn_seconds": null, "pcnn_seconds": 0.03, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 93.4343, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxKNN", "run_name": "K10", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 93.4343, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxS_frozen", "run_name": "S_frozen_vecinos5", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 5.0, "calibrated_tau": null, "acc1": 94.9495, "acc_af": 94.5205, "acc_cc": 96.1538, "delta_vs_classifier": 1.5152, "delta_vs_knn": 1.5152, "knn_seconds": null, "pcnn_seconds": 3.91, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 94.4444, "acc_af": 93.8356, "acc_cc": 96.1538, "delta_vs_classifier": 1.0101, "delta_vs_knn": 1.0101, "knn_seconds": null, "pcnn_seconds": 2.66, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxNCD", "run_name": "NCD_huff0_ncd_uniform32_vecinos1_exp", "compressor": "huff0", "discretization": "uniform32", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 94.4444, "acc_af": 95.2055, "acc_cc": 92.3077, "delta_vs_classifier": 1.0101, "delta_vs_knn": 1.0101, "knn_seconds": null, "pcnn_seconds": 0.04, "rank_in_method": 1.0 }, { "data_mode": "Unsegmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "C", "run_name": "classifier_c", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 26.2626, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": null, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Unsegmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxKNN", "run_name": "K1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": null, "calibrated_tau": null, "acc1": 26.2626, "acc_af": null, "acc_cc": null, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": 0.0026, "pcnn_seconds": null, "rank_in_method": 1.0 }, { "data_mode": "Unsegmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxS_frozen", "run_name": "S_frozen_vecinos3", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 3.0, "calibrated_tau": null, "acc1": 26.2626, "acc_af": 0.0, "acc_cc": 100.0, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": 0.0027, "pcnn_seconds": 3.18, "rank_in_method": 1.0 }, { "data_mode": "Unsegmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxS_finetuned", "run_name": "S_finetuned_vecinos1", "compressor": null, "discretization": null, "exp_mapping": null, "n_neighbors": 1.0, "calibrated_tau": null, "acc1": 26.2626, "acc_af": 0.0, "acc_cc": 100.0, "delta_vs_classifier": 0.0, "delta_vs_knn": 0.0, "knn_seconds": 0.0028, "pcnn_seconds": 2.51, "rank_in_method": 1.0 }, { "data_mode": "Unsegmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_huff0_ncd_ternary3_vecinos7_linear", "compressor": "huff0", "discretization": "ternary3", "exp_mapping": "linear", "n_neighbors": 7.0, "calibrated_tau": 1.0, "acc1": 74.2424, "acc_af": 92.4658, "acc_cc": 23.0769, "delta_vs_classifier": 47.9798, "delta_vs_knn": 47.9798, "knn_seconds": 0.0027, "pcnn_seconds": 0.06, "rank_in_method": 1.0 }];
const TOP3 = [{ "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "nano", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax64_vecinos7_exp", "compressor": "snappy", "discretization": "sax64", "exp_mapping": "exp", "n_neighbors": 7.0, "calibrated_tau": 3.0166, "acc1": 82.8283, "acc_af": 78.7671, "acc_cc": 94.2308, "delta_vs_classifier": 3.5354, "delta_vs_knn": -2.5253, "knn_seconds": 0.0067, "pcnn_seconds": 0.07, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "nano", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax64_vecinos5_exp", "compressor": "snappy", "discretization": "sax64", "exp_mapping": "exp", "n_neighbors": 5.0, "calibrated_tau": 3.0166, "acc1": 82.3232, "acc_af": 78.0822, "acc_cc": 94.2308, "delta_vs_classifier": 3.0303, "delta_vs_knn": -3.0303, "knn_seconds": 0.0067, "pcnn_seconds": 0.06, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "nano", "method": "CxNCD", "run_name": "NCD_lzav_ncd_sax32_vecinos5_exp", "compressor": "lzav", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 5.0, "calibrated_tau": 3.9661, "acc1": 82.3232, "acc_af": 78.0822, "acc_cc": 94.2308, "delta_vs_classifier": 3.0303, "delta_vs_knn": -3.0303, "knn_seconds": 0.0067, "pcnn_seconds": 0.1, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "pico", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax32_vecinos7_exp", "compressor": "snappy", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 7.0, "calibrated_tau": 4.0012, "acc1": 78.7879, "acc_af": 72.6027, "acc_cc": 96.1538, "delta_vs_classifier": 10.6061, "delta_vs_knn": -9.596, "knn_seconds": 0.0042, "pcnn_seconds": 0.05, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "pico", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax32_vecinos3_exp", "compressor": "snappy", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 3.0, "calibrated_tau": 4.6026, "acc1": 78.2828, "acc_af": 71.2329, "acc_cc": 98.0769, "delta_vs_classifier": 10.101, "delta_vs_knn": -10.101, "knn_seconds": 0.0042, "pcnn_seconds": 0.05, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "pico", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax32_vecinos5_exp", "compressor": "snappy", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 5.0, "calibrated_tau": 4.0347, "acc1": 78.2828, "acc_af": 71.9178, "acc_cc": 96.1538, "delta_vs_classifier": 10.101, "delta_vs_knn": -10.101, "knn_seconds": 0.0042, "pcnn_seconds": 0.07, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_lzav_ncd_sax32_vecinos1_exp", "compressor": "lzav", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 4.3192, "acc1": 76.7677, "acc_af": 69.863, "acc_cc": 96.1538, "delta_vs_classifier": 6.0606, "delta_vs_knn": -9.596, "knn_seconds": 0.0042, "pcnn_seconds": 0.08, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_lz4_ncd_sax32_vecinos1_exp", "compressor": "lz4", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 4.7646, "acc1": 76.2626, "acc_af": 69.1781, "acc_cc": 96.1538, "delta_vs_classifier": 5.5556, "delta_vs_knn": -10.101, "knn_seconds": 0.0042, "pcnn_seconds": 0.08, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_zstd_ncd_sax32_vecinos1_exp", "compressor": "zstd", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 76.2626, "acc_af": 69.1781, "acc_cc": 96.1538, "delta_vs_classifier": 5.5556, "delta_vs_knn": -10.101, "knn_seconds": 0.0042, "pcnn_seconds": 0.08, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "nano", "method": "CxNCD", "run_name": "NCD_snappy_ncd_ternary3_vecinos1_exp", "compressor": "snappy", "discretization": "ternary3", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 88.3838, "acc_af": 86.3014, "acc_cc": 94.2308, "delta_vs_classifier": 2.0202, "delta_vs_knn": 0.5051, "knn_seconds": 0.0077, "pcnn_seconds": 0.04, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "nano", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax64_vecinos3_exp", "compressor": "snappy", "discretization": "sax64", "exp_mapping": "exp", "n_neighbors": 3.0, "calibrated_tau": 3.0185, "acc1": 88.3838, "acc_af": 84.9315, "acc_cc": 98.0769, "delta_vs_classifier": 2.0202, "delta_vs_knn": 0.5051, "knn_seconds": 0.0077, "pcnn_seconds": 0.06, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "nano", "method": "CxNCD", "run_name": "NCD_lz4_ncd_ternary3_vecinos7_linear", "compressor": "lz4", "discretization": "ternary3", "exp_mapping": "linear", "n_neighbors": 7.0, "calibrated_tau": 1.0, "acc1": 88.3838, "acc_af": 84.9315, "acc_cc": 98.0769, "delta_vs_classifier": 2.0202, "delta_vs_knn": 0.5051, "knn_seconds": 0.0077, "pcnn_seconds": 0.08, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "pico", "method": "CxNCD", "run_name": "NCD_snappy_ncd_uniform64_vecinos1_exp", "compressor": "snappy", "discretization": "uniform64", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 89.3939, "acc_af": 86.9863, "acc_cc": 96.1538, "delta_vs_classifier": 3.0303, "delta_vs_knn": -0.5051, "knn_seconds": 0.0065, "pcnn_seconds": 0.04, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "pico", "method": "CxNCD", "run_name": "NCD_lz4_ncd_sax32_vecinos1_exp", "compressor": "lz4", "discretization": "sax32", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 4.7398, "acc1": 89.3939, "acc_af": 86.9863, "acc_cc": 96.1538, "delta_vs_classifier": 3.0303, "delta_vs_knn": -0.5051, "knn_seconds": 0.0065, "pcnn_seconds": 0.05, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "pico", "method": "CxNCD", "run_name": "NCD_snappy_ncd_uniform64_vecinos3_exp", "compressor": "snappy", "discretization": "uniform64", "exp_mapping": "exp", "n_neighbors": 3.0, "calibrated_tau": 6.0, "acc1": 88.8889, "acc_af": 86.3014, "acc_cc": 96.1538, "delta_vs_classifier": 2.5253, "delta_vs_knn": -1.0101, "knn_seconds": 0.0065, "pcnn_seconds": 0.04, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "small", "method": "CxNCD", "run_name": "NCD_snappy_ncd_uniform64_vecinos7_exp", "compressor": "snappy", "discretization": "uniform64", "exp_mapping": "exp", "n_neighbors": 7.0, "calibrated_tau": 6.0, "acc1": 89.3939, "acc_af": 89.726, "acc_cc": 88.4615, "delta_vs_classifier": 1.0101, "delta_vs_knn": 0.5051, "knn_seconds": 0.0068, "pcnn_seconds": 0.14, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "small", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax64_vecinos7_exp", "compressor": "snappy", "discretization": "sax64", "exp_mapping": "exp", "n_neighbors": 7.0, "calibrated_tau": 3.0093, "acc1": 89.3939, "acc_af": 91.0959, "acc_cc": 84.6154, "delta_vs_classifier": 1.0101, "delta_vs_knn": 0.5051, "knn_seconds": 0.0068, "pcnn_seconds": 0.15, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "small", "method": "CxNCD", "run_name": "NCD_zstd_ncd_sax64_vecinos7_linear", "compressor": "zstd", "discretization": "sax64", "exp_mapping": "linear", "n_neighbors": 7.0, "calibrated_tau": 1.0, "acc1": 89.3939, "acc_af": 89.726, "acc_cc": 88.4615, "delta_vs_classifier": 1.0101, "delta_vs_knn": 0.5051, "knn_seconds": 0.0068, "pcnn_seconds": 0.35, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax64_vecinos7_linear", "compressor": "snappy", "discretization": "sax64", "exp_mapping": "linear", "n_neighbors": 7.0, "calibrated_tau": 1.0, "acc1": 89.899, "acc_af": 90.411, "acc_cc": 88.4615, "delta_vs_classifier": 5.5556, "delta_vs_knn": 1.0101, "knn_seconds": 0.0058, "pcnn_seconds": 0.1, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax32_vecinos7_linear", "compressor": "snappy", "discretization": "sax32", "exp_mapping": "linear", "n_neighbors": 7.0, "calibrated_tau": 1.0, "acc1": 88.8889, "acc_af": 88.3562, "acc_cc": 90.3846, "delta_vs_classifier": 4.5455, "delta_vs_knn": 0.0, "knn_seconds": 0.0058, "pcnn_seconds": 0.1, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "jumbo", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxNCD", "run_name": "NCD_snappy_ncd_sax64_vecinos5_exp", "compressor": "snappy", "discretization": "sax64", "exp_mapping": "exp", "n_neighbors": 5.0, "calibrated_tau": 3.0122, "acc1": 88.3838, "acc_af": 88.3562, "acc_cc": 88.4615, "delta_vs_classifier": 4.0404, "delta_vs_knn": -0.5051, "knn_seconds": 0.0058, "pcnn_seconds": 0.08, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "CxNCD", "run_name": "NCD_zstd_ncd_sax16_vecinos1_exp", "compressor": "zstd", "discretization": "sax16", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 5.0694, "acc1": 99.4949, "acc_af": 99.3151, "acc_cc": 100.0, "delta_vs_classifier": 2.0202, "delta_vs_knn": 0.0, "knn_seconds": 0.0052, "pcnn_seconds": 0.05, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "CxNCD", "run_name": "NCD_zstd_ncd_sax16_vecinos7_exp", "compressor": "zstd", "discretization": "sax16", "exp_mapping": "exp", "n_neighbors": 7.0, "calibrated_tau": 5.1528, "acc1": 99.4949, "acc_af": 99.3151, "acc_cc": 100.0, "delta_vs_classifier": 2.0202, "delta_vs_knn": 0.0, "knn_seconds": 0.0052, "pcnn_seconds": 0.1, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "mst", "size": "base", "method": "CxNCD", "run_name": "NCD_snappy_ncd_ternary3_vecinos5_exp", "compressor": "snappy", "discretization": "ternary3", "exp_mapping": "exp", "n_neighbors": 5.0, "calibrated_tau": 5.1527, "acc1": 98.9899, "acc_af": 98.6301, "acc_cc": 100.0, "delta_vs_classifier": 1.5152, "delta_vs_knn": -0.5051, "knn_seconds": 0.0052, "pcnn_seconds": 0.04, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "CxNCD", "run_name": "NCD_huff0_ncd_sax16_vecinos1_exp", "compressor": "huff0", "discretization": "sax16", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 99.4949, "acc_af": 99.3151, "acc_cc": 100.0, "delta_vs_classifier": 0.5051, "delta_vs_knn": 0.0, "knn_seconds": 0.0059, "pcnn_seconds": 0.05, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "CxNCD", "run_name": "NCD_huff0_ncd_sax16_vecinos3_exp", "compressor": "huff0", "discretization": "sax16", "exp_mapping": "exp", "n_neighbors": 3.0, "calibrated_tau": 5.7383, "acc1": 99.4949, "acc_af": 99.3151, "acc_cc": 100.0, "delta_vs_classifier": 0.5051, "delta_vs_knn": 0.0, "knn_seconds": 0.0059, "pcnn_seconds": 0.05, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "resnet18", "training_regime": "Scratch", "sampling": "none", "size": "base", "method": "CxNCD", "run_name": "NCD_huff0_ncd_uniform16_vecinos3_exp", "compressor": "huff0", "discretization": "uniform16", "exp_mapping": "exp", "n_neighbors": 3.0, "calibrated_tau": 6.0, "acc1": 99.4949, "acc_af": 99.3151, "acc_cc": 100.0, "delta_vs_classifier": 0.5051, "delta_vs_knn": 0.0, "knn_seconds": 0.0059, "pcnn_seconds": 0.05, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_snappy_ncd_uniform16_vecinos1_exp", "compressor": "snappy", "discretization": "uniform16", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 5.5872, "acc1": 81.8182, "acc_af": 78.0822, "acc_cc": 92.3077, "delta_vs_classifier": 9.596, "delta_vs_knn": -4.5455, "knn_seconds": null, "pcnn_seconds": 0.03, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_snappy_ncd_uniform16_vecinos5_exp", "compressor": "snappy", "discretization": "uniform16", "exp_mapping": "exp", "n_neighbors": 5.0, "calibrated_tau": 4.5992, "acc1": 81.3131, "acc_af": 76.7123, "acc_cc": 94.2308, "delta_vs_classifier": 9.0909, "delta_vs_knn": -5.0505, "knn_seconds": null, "pcnn_seconds": 0.04, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_zstd_ncd_uniform16_vecinos1_exp", "compressor": "zstd", "discretization": "uniform16", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 81.3131, "acc_af": 77.3973, "acc_cc": 92.3077, "delta_vs_classifier": 9.0909, "delta_vs_knn": -5.0505, "knn_seconds": null, "pcnn_seconds": 0.04, "rank_in_method": 3.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxNCD", "run_name": "NCD_huff0_ncd_uniform32_vecinos1_exp", "compressor": "huff0", "discretization": "uniform32", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 6.0, "acc1": 94.4444, "acc_af": 95.2055, "acc_cc": 92.3077, "delta_vs_classifier": 1.0101, "delta_vs_knn": 1.0101, "knn_seconds": null, "pcnn_seconds": 0.04, "rank_in_method": 1.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxNCD", "run_name": "NCD_lz4_ncd_uniform32_vecinos1_exp", "compressor": "lz4", "discretization": "uniform32", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 3.1289, "acc1": 94.4444, "acc_af": 95.2055, "acc_cc": 92.3077, "delta_vs_classifier": 1.0101, "delta_vs_knn": 1.0101, "knn_seconds": null, "pcnn_seconds": 0.04, "rank_in_method": 2.0 }, { "data_mode": "Segmented", "arch": "vit", "training_regime": "Scratch", "sampling": "none", "size": "tiny", "method": "CxNCD", "run_name": "NCD_zlib_ncd_sax64_vecinos1_exp", "compressor": "zlib", "discretization": "sax64", "exp_mapping": "exp", "n_neighbors": 1.0, "calibrated_tau": 4.7683, "acc1": 94.4444, "acc_af": 95.2055, "acc_cc": 92.3077, "delta_vs_classifier": 1.0101, "delta_vs_knn": 1.0101, "knn_seconds": null, "pcnn_seconds": 0.05, "rank_in_method": 3.0 }, { "data_mode": "Unsegmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_huff0_ncd_ternary3_vecinos7_linear", "compressor": "huff0", "discretization": "ternary3", "exp_mapping": "linear", "n_neighbors": 7.0, "calibrated_tau": 1.0, "acc1": 74.2424, "acc_af": 92.4658, "acc_cc": 23.0769, "delta_vs_classifier": 47.9798, "delta_vs_knn": 47.9798, "knn_seconds": 0.0027, "pcnn_seconds": 0.06, "rank_in_method": 1.0 }, { "data_mode": "Unsegmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_huff0_ncd_ternary3_vecinos5_linear", "compressor": "huff0", "discretization": "ternary3", "exp_mapping": "linear", "n_neighbors": 5.0, "calibrated_tau": 1.0, "acc1": 73.7374, "acc_af": 92.4658, "acc_cc": 21.1538, "delta_vs_classifier": 47.4747, "delta_vs_knn": 47.4747, "knn_seconds": 0.0037, "pcnn_seconds": 0.06, "rank_in_method": 2.0 }, { "data_mode": "Unsegmented", "arch": "vit", "training_regime": "Scratch", "sampling": "mst", "size": "tiny", "method": "CxNCD", "run_name": "NCD_huff0_ncd_ternary3_vecinos3_linear", "compressor": "huff0", "discretization": "ternary3", "exp_mapping": "linear", "n_neighbors": 3.0, "calibrated_tau": 1.0, "acc1": 73.7374, "acc_af": 93.8356, "acc_cc": 17.3077, "delta_vs_classifier": 47.4747, "delta_vs_knn": 47.4747, "knn_seconds": 0.0033, "pcnn_seconds": 0.07, "rank_in_method": 3.0 }];
/*__DATA_END__*/

(function () {
  "use strict";

  /* ---------------------------------------------------------
     Utilidades
     --------------------------------------------------------- */
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const nf = (v, d = 2) => (v == null || isNaN(v)) ? "—" : Number(v).toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = (v, d = 2) => `${nf(v, d)}%`;
  const pp = (v, d = 2) => `${v >= 0 ? "+" : "−"}${nf(Math.abs(v), d)} p.p.`;
  const sec = (v, d = 2) => `${nf(v, d)} s`;
  const range = (arr, f, sep = "–") => {
    const a = arr.filter(v => v != null && !isNaN(v));
    if (!a.length) return "—";
    const lo = Math.min(...a), hi = Math.max(...a);
    return lo === hi ? f(lo) : `${f(lo).replace(/ (s|p\.p\.)$|%$/, "")}${sep}${f(hi)}`;
  };
  const uniq = a => [...new Set(a)];

  const METHODS = ["C", "CxKNN", "CxS_frozen", "CxS_finetuned", "CxNCD"];
  const M_LABEL = { C: "Base C", CxKNN: "C × k-NN", CxS_frozen: "C × S (frozen)", CxS_finetuned: "C × S (finetuned)", CxNCD: "C × NCD (proposto)" };
  const M_COLOR = { C: "#8b97a6", CxKNN: "#3fbf6a", CxS_frozen: "#3b8fd9", CxS_finetuned: "#a77bd6", CxNCD: "#ff8a1f" };
  const SIZE_ORDER = ["pico", "nano", "tiny", "small", "base"];
  const SIZE_LABEL = { pico: "Pico", nano: "Nano", tiny: "Tiny", small: "Small", base: "Base" };
  const ARCH_LABEL = { jumbo: "Jumbo", vit: "ViT", resnet18: "ResNet-18" };
  const AF = "#e0b341", CC = "#4fc3c8";

  const find = (o) => BEST.find(r => Object.entries(o).every(([k, v]) => r[k] === v));
  const J = (sampling, size, method) => find({ data_mode: "Segmented", arch: "jumbo", training_regime: "Scratch", sampling, size, method });
  const expKey = r => [r.data_mode, r.arch, r.training_regime, r.sampling, r.size].join("|");
  const expLabel = r => `${r.data_mode === "Segmented" ? "Segm." : "Não segm."} · ${ARCH_LABEL[r.arch] || r.arch}-${SIZE_LABEL[r.size] || r.size} · ${r.training_regime} · ${r.sampling}`;
  const sizesWith = (sampling, methods) => SIZE_ORDER.filter(s => methods.every(m => J(sampling, s, m)));

  /* ---------------------------------------------------------
     Métricas derivadas (todas calculadas a partir dos CSVs)
     --------------------------------------------------------- */
  const M = {};
  function computeMetrics() {
    const noneNcd = sizesWith("none", ["C", "CxS_frozen", "CxNCD"]);
    M.noneSizesNcd = noneNcd;
    M.ncdVsC = noneNcd.map(s => J("none", s, "CxNCD").acc1 - J("none", s, "C").acc1);
    M.ncdVsFrozen = noneNcd.map(s => J("none", s, "CxNCD").acc1 - J("none", s, "CxS_frozen").acc1);
    M.ncdTimeNone = noneNcd.map(s => J("none", s, "CxNCD").pcnn_seconds);
    M.frozenTimeNone = noneNcd.map(s => J("none", s, "CxS_frozen").pcnn_seconds);
    const ftNone = SIZE_ORDER.map(s => J("none", s, "CxS_finetuned")).filter(Boolean);
    M.ftNoneAcc = ftNone.map(r => r.acc1);
    M.ftNoneTime = ftNone.map(r => r.pcnn_seconds);
    const ftNcd = sizesWith("none", ["CxS_finetuned", "CxNCD"]);
    M.ftVsNcdFactor = ftNcd.map(s => J("none", s, "CxS_finetuned").pcnn_seconds / J("none", s, "CxNCD").pcnn_seconds);

    const mstRer = BEST.filter(r => r.data_mode === "Segmented" && r.arch === "jumbo" && r.training_regime === "Scratch" && r.sampling === "mst" && ["CxS_frozen", "CxS_finetuned", "CxNCD"].includes(r.method));
    M.mstAccCC = mstRer.map(r => r.acc_cc);
    const bothNcd = SIZE_ORDER.filter(s => J("none", s, "CxNCD") && J("mst", s, "CxNCD"));
    M.bothNcdSizes = bothNcd;
    M.ncdAfNone = bothNcd.map(s => J("none", s, "CxNCD").acc_af);
    M.ncdAfMst = bothNcd.map(s => J("mst", s, "CxNCD").acc_af);
    const bothC = SIZE_ORDER.filter(s => J("none", s, "C") && J("mst", s, "C"));
    M.cNone = bothC.map(s => J("none", s, "C").acc1);
    M.cMst = bothC.map(s => J("mst", s, "C").acc1);

    const vitN = (m) => find({ data_mode: "Segmented", arch: "vit", training_regime: "Scratch", sampling: "none", size: "tiny", method: m });
    M.vitC = vitN("C") && vitN("C").acc1;
    M.vitNcd = vitN("CxNCD") && vitN("CxNCD").acc1;
    const sat = BEST.filter(r => r.data_mode === "Segmented" && (r.training_regime === "Pretrained" || r.arch === "resnet18"));
    M.sat = sat.map(r => r.acc1);
    const unsegC = find({ data_mode: "Unsegmented", method: "C" });
    M.unsegC = unsegC && unsegC.acc1;
    M.knnTimes = BEST.map(r => r.knn_seconds).filter(v => v != null);
    const sAllTimes = BEST.filter(r => r.data_mode === "Segmented" && r.arch === "jumbo" && r.training_regime === "Scratch" && r.method === "CxS_finetuned").map(r => r.pcnn_seconds);

    const T = {
      unseg_c: pct(M.unsegC),
      vit_seg_none_c: pct(M.vitC),
      vit_seg_none_ncd: pct(M.vitNcd),
      ncd_vs_c_range: range(M.ncdVsC, pp, " a "),
      ncd_vs_frozen_range: range(M.ncdVsFrozen, pp, " a "),
      ncd_time_range: range(M.ncdTimeNone, sec),
      frozen_time_range: range(M.frozenTimeNone, sec),
      ft_none_range: range(M.ftNoneAcc, pct),
      ft_time_range: range(M.ftNoneTime, sec),
      ft_vs_ncd_factor: range(M.ftVsNcdFactor, v => `${nf(v, 0)}×`),
      saturation_range: range(M.sat, pct),
      mst_cc_range: range(M.mstAccCC, v => pct(v, 1)),
      s_all_time_range: range(sAllTimes, sec),
      knn_time_range: range(M.knnTimes, v => sec(v, 4)),
    };
    $$("[data-metric]").forEach(el => { el.textContent = T[el.dataset.metric] ?? "—"; });
  }

  /* ---------------------------------------------------------
     Chart.js — padrões e plugin de rótulos de valor
     --------------------------------------------------------- */
  const charts = {};
  function initChartDefaults() {
    if (!window.Chart) return;
    Chart.defaults.color = "#cfe0f2";
    Chart.defaults.borderColor = "rgba(36,71,109,.55)";
    Chart.defaults.font.family = "Inter, 'Segoe UI', Arial, sans-serif";
    Chart.defaults.font.size = 13;
    Chart.defaults.plugins.legend.labels.boxWidth = 14;
    Chart.register({
      id: "valueLabels",
      afterDatasetsDraw(chart, _a, opts) {
        if (!opts || !opts.enabled) return;
        const { ctx } = chart;
        ctx.save();
        ctx.font = `600 ${opts.size || 11}px Inter, Arial, sans-serif`;
        ctx.fillStyle = "#e8eef6";
        ctx.textAlign = "center";
        chart.data.datasets.forEach((ds, i) => {
          const meta = chart.getDatasetMeta(i);
          if (meta.hidden) return;
          meta.data.forEach((el, j) => {
            const v = ds.data[j];
            if (v == null) return;
            const t = opts.format ? opts.format(v, ds, j) : String(v);
            ctx.lineWidth = 3.5;
            ctx.strokeStyle = "rgba(7,18,31,.96)";
            ctx.strokeText(t, el.x, el.y - 6);
            ctx.fillText(t, el.x, el.y - 6);
          });
        });
        ctx.restore();
      },
    });
  }
  function makeChart(id, cfg) {
    if (!window.Chart) { const c = document.getElementById(id); if (c) c.parentElement.innerHTML = '<p class="note">Chart.js indisponível.</p>'; return null; }
    if (charts[id]) charts[id].destroy();
    charts[id] = new Chart(document.getElementById(id), cfg);
    return charts[id];
  }
  const baseOpts = (extra = {}) => Object.assign({
    responsive: true, maintainAspectRatio: false, animation: { duration: 700 },
    plugins: { legend: { position: "top" }, tooltip: { callbacks: {} } },
  }, extra);

  /* ---------------------------------------------------------
     Slide 3 — gráficos por regime
     --------------------------------------------------------- */
  function s3Charts(regime) {
    const sizes = SIZE_ORDER.filter(s => J(regime, s, "C") && (J(regime, s, "CxNCD") || J(regime, s, "CxS_finetuned")) && s !== "base");
    makeChart("chartS3Main", {
      type: "bar",
      data: {
        labels: sizes.map(s => `Jumbo-${SIZE_LABEL[s]}`),
        datasets: METHODS.map(m => ({
          label: M_LABEL[m], backgroundColor: M_COLOR[m], borderColor: "#0b1f33", borderWidth: 1,
          data: sizes.map(s => { const r = J(regime, s, m); return r ? r.acc1 : null; }),
        })),
      },
      options: baseOpts({
        scales: { y: { min: 60, max: 106, title: { display: true, text: "Acurácia Top-1 no teste (%)" }, ticks: { stepSize: 10, callback: v => v <= 100 ? v : "" } } },
        plugins: {
          legend: { position: "top", labels: { font: { size: 12 }, padding: 12 } },
          title: { display: true, text: `Acurácia Top-1 — Jumbo · Scratch · Segmented · regime ${regime}` + (regime === "mst" ? " (Small: sem S_frozen/NCD no CSV)" : ""), font: { size: 15 } },
          tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.raw == null ? "sem execução" : pct(c.raw)}` } },
          valueLabels: { enabled: true, size: 11, format: v => nf(v, 1) },
        },
      }),
    });

    if (regime === "none") {
      const ss = M.noneSizesNcd;
      const ms = ["CxS_frozen", "CxS_finetuned", "CxNCD"];
      makeChart("chartS3Sub", {
        type: "bar",
        data: {
          labels: ss.map(s => `Jumbo-${SIZE_LABEL[s]}`),
          datasets: ms.map(m => ({ label: M_LABEL[m], backgroundColor: M_COLOR[m], borderColor: "#0b1f33", borderWidth: 1, data: ss.map(s => { const r = J("none", s, m); return r ? r.pcnn_seconds : null; }) })),
        },
        options: baseOpts({
          indexAxis: "x",
          scales: { y: { type: "logarithmic", min: 0.02, max: 25, title: { display: true, text: "Tempo (s, escala log)" }, ticks: { callback: v => [0.04, 0.1, 0.5, 1, 5, 10].includes(+v) ? nf(v, v < 1 ? 2 : 0) : "" } } },
          plugins: {
            legend: { position: "top", labels: { font: { size: 11.5 }, padding: 10 } },
            title: { display: true, text: "Latência do re-ranking (pcnn_seconds) — regime none", font: { size: 14 } },
            tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.raw == null ? "—" : sec(c.raw)}` } },
            valueLabels: { enabled: true, size: 11, format: v => nf(v, 2) },
          },
        }),
      });
    } else {
      const ss = M.bothNcdSizes;
      const ds = [
        { label: "A. fraterculus (none)", backgroundColor: "rgba(224,179,65,.42)", borderColor: AF, borderWidth: 2, data: ss.map(s => J("none", s, "CxNCD").acc_af) },
        { label: "A. fraterculus (mst)", backgroundColor: AF, borderColor: "#0b1f33", borderWidth: 1, data: ss.map(s => J("mst", s, "CxNCD").acc_af) },
        { label: "C. capitata (none)", backgroundColor: "rgba(79,195,200,.42)", borderColor: CC, borderWidth: 2, data: ss.map(s => J("none", s, "CxNCD").acc_cc) },
        { label: "C. capitata (mst)", backgroundColor: CC, borderColor: "#0b1f33", borderWidth: 1, data: ss.map(s => J("mst", s, "CxNCD").acc_cc) },
      ];
      makeChart("chartS3Sub", {
        type: "bar",
        data: { labels: ss.map(s => `Jumbo-${SIZE_LABEL[s]}`), datasets: ds },
        options: baseOpts({
          scales: { y: { min: 60, max: 106, title: { display: true, text: "Acurácia por espécie (%)" }, ticks: { stepSize: 10, callback: v => v <= 100 ? v : "" } } },
          plugins: {
            legend: { position: "top", labels: { font: { size: 11.5 }, padding: 10 } },
            title: { display: true, text: "C × NCD por espécie: none vs. mst", font: { size: 14 } },
            tooltip: { callbacks: { label: c => `${c.dataset.label}: ${pct(c.raw)}` } },
            valueLabels: { enabled: true, size: 10.5, format: v => nf(v, 1) },
          },
        }),
      });
    }

    const tag = $("#regimeTag");
    const ins = $("#s3Insights");
    if (regime === "none") {
      tag.className = "regime-tag";
      tag.innerHTML = "Regime <code>none</code> — amostragem padrão (sem reponderação)";
      ins.innerHTML = `
        <div class="ins"><b>${range(M.ncdVsC, pp, " a ")}</b>Ganho de C × NCD sobre a base C em todas as escalas</div>
        <div class="ins blue"><b>${range(M.ncdVsFrozen, pp, " a ")}</b>Supera C × S<sub>frozen</sub> em todas as escalas, sem treinar S</div>
        <div class="ins purple"><b>${range(M.ncdTimeNone, sec)}</b>Latência NCD vs. ${range(M.frozenTimeNone, sec)} (S<sub>frozen</sub>) e ${range(M.ftNoneTime, sec)} (S<sub>finetuned</sub>)</div>`;
    } else {
      tag.className = "regime-tag mst";
      tag.innerHTML = "Regime <code>mst</code> — reponderação condicional FG-CCDB";
      ins.innerHTML = `
        <div class="ins cc"><b>${range(M.mstAccCC, v => pct(v, 1))}</b><em>C. capitata</em> (minoritária) com re-rankers sob <code>mst</code></div>
        <div class="ins af"><b>${range(M.ncdAfNone, v => pct(v, 1))} → ${range(M.ncdAfMst, v => pct(v, 1))}</b><em>A. fraterculus</em> em C × NCD (none → mst)</div>
        <div class="ins gray"><b>${range(M.cNone, v => pct(v, 1))} → ${range(M.cMst, v => pct(v, 1))}</b>Base C (pico/nano/tiny): <code>mst</code> penaliza a base neste acervo</div>`;
    }
  }

  /* ---------------------------------------------------------
     Pipeline SVG C × NCD (usado no Slide 3 e no Apêndice 4)
     --------------------------------------------------------- */
  const COMPRESSORS = (() => {
    const cnt = {};
    TOP3.concat(BEST).forEach(r => { if (r.compressor) cnt[r.compressor] = (cnt[r.compressor] || 0) + 1; });
    const nice = { snappy: "Snappy", lzav: "LZAV", zstd: "Zstd", huff0: "Huff0", lz4: "LZ4", zlib: "Zlib" };
    return Object.keys(cnt).sort((a, b) => cnt[b] - cnt[a]).map(c => nice[c] || c);
  })();
  const DISCS = (() => {
    const fam = d => d.replace(/\d+$/, "");
    const nice = { sax: "SAX", uniform: "Uniform", ternary: "Ternary" };
    return uniq(TOP3.concat(BEST).map(r => r.discretization).filter(Boolean).map(fam)).map(f => nice[f] || f);
  })();

  function buildPipeline(svg) {
    const zVals = [0.9, 0.2, 0.6, 0.75, 0.1, 0.45, 0.85, 0.3, 0.55, 0.05, 0.7, 0.35, 0.95, 0.15, 0.5, 0.65];
    const zCells = zVals.map((v, i) => `<rect class="pp-cell" x="${100 + i * 22}" y="160" width="22" height="26" fill="hsl(${200 - v * 170},70%,${35 + v * 25}%)"/>`).join("");
    const sym = "cadbbacdaacbdcab".split("");
    const symN = "cadbbacdbacbdcab".split("");
    const symRow = (arr, x, y, other, dx = 13) => arr.map((c, i) => `<text x="${x + i * dx}" y="${y}" font-family="monospace" font-size="14" fill="${other && other[i] !== c ? "#e8665a" : "#cfe0f2"}">${c}</text>`).join("");
    svg.innerHTML = `
      <defs>
        <marker id="arr_${svg.id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="#6f8aa6"/></marker>
        <marker id="arrO_${svg.id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="#ff8a1f"/></marker>
      </defs>
      <!-- Passo 1: imagem + codificador C -->
      <g class="pp-node" data-s="1">
        <rect x="14" y="30" width="72" height="72" rx="8" fill="#e9e4d4" stroke="#24476d"/>
        <ellipse cx="50" cy="70" rx="9" ry="16" fill="#6b4b1c"/><circle cx="50" cy="50" r="7" fill="#7a2d24"/>
        <path d="M42 64 L22 84 M58 64 L78 84" stroke="#c99a2e" stroke-width="5" stroke-linecap="round"/>
        <text x="50" y="120" class="pp-sub">consulta x</text>
        <path d="M88 66 H116" class="pp-arrow" marker-end="url(#arr_${svg.id})"/>
        <rect x="120" y="22" width="200" height="90" rx="10" class="pp-box enc"/>
        ${[0, 1, 2, 3, 4].map(i => `<rect x="${134 + i * 36}" y="66" width="28" height="34" rx="4" fill="#1d3f66" stroke="#3b8fd9"/>`).join("")}
        <text x="220" y="46" class="pp-title">Codificador C</text>
        <text x="220" y="61" class="pp-sub">ViT + Jumbo Token</text>
      </g>
      <g class="pp-node pp-head" data-s="1" data-head="1">
        <path d="M322 66 H346" class="pp-arrow" marker-end="url(#arr_${svg.id})"/>
        <rect x="350" y="36" width="96" height="60" rx="10" class="pp-box head"/>
        <text x="398" y="62" class="pp-title" style="font-size:14px">Cabeça</text>
        <text x="398" y="78" class="pp-sub">linear + softmax</text>
      </g>
      <g class="pp-node" data-s="1">
        <rect x="468" y="40" width="22" height="56" fill="${AF}" opacity=".9"/><rect x="498" y="72" width="22" height="24" fill="${CC}" opacity=".9"/>
        <text x="494" y="114" class="pp-sub">C(x, c)</text>
        <text x="494" y="128" class="pp-sub" data-keep="1">preservado</text>
      </g>
      <!-- Passo 2: desconexão da cabeça -->
      <g class="pp-node" data-s="2">
        <line x1="334" y1="22" x2="334" y2="110" class="pp-cut" stroke-dasharray="6 5"/>
        <text x="334" y="16" class="pp-sub" style="fill:#e8665a;font-weight:700">✂ cabeça removida p/ extração</text>
      </g>
      <!-- Passo 3: embedding z -->
      <g class="pp-node" data-s="3">
        <path d="M220 114 V154" class="pp-arrow" marker-end="url(#arr_${svg.id})"/>
        ${zCells}
        <text x="276" y="206" class="pp-sub">embedding z(x) ∈ ℝᵈ (representação antes da cabeça)</text>
      </g>
      <!-- Passo 4: discretização + FAISS -->
      <g class="pp-node" data-s="4">
        <path d="M180 212 V240" class="pp-arrow" marker-end="url(#arr_${svg.id})"/>
        <rect x="24" y="244" width="262" height="96" rx="10" class="pp-box disc"/>
        <text x="155" y="266" class="pp-title" style="font-size:14.5px">Discretização q(·) sem treino</text>
        <text x="155" y="283" class="pp-sub">${DISCS.join(" · ")}</text>
        <text x="40" y="318" font-size="14" fill="#9fb3c8" font-family="monospace">u =</text>${symRow(sym, 74, 318, null, 11)}
        <path d="M372 212 V240" class="pp-arrow" marker-end="url(#arr_${svg.id})"/>
        <rect x="300" y="244" width="240" height="96" rx="10" class="pp-box disc"/>
        <text x="420" y="266" class="pp-title" style="font-size:14.5px">FAISS · classes Top-K</text>
        <text x="420" y="283" class="pp-sub">vizinho nn_c do treino → v = q(z(nn))</text>
        <text x="312" y="318" font-size="14" fill="#9fb3c8" font-family="monospace">v =</text>${symRow(symN, 342, 318, sym, 11)}
      </g>
      <!-- Passo 5: compressão sem perdas -->
      <g class="pp-node" data-s="5">
        <path d="M155 342 V366 M420 342 V366" class="pp-arrow" marker-end="url(#arr_${svg.id})"/>
        <rect x="24" y="370" width="516" height="58" rx="10" class="pp-box comp"/>
        <text x="282" y="392" class="pp-title" style="font-size:14.5px">Compressor sem perdas: Z(u), Z(v), Z(u ‖ v)</text>
        <text x="282" y="412" class="pp-sub">${COMPRESSORS.join(" · ")}</text>
      </g>
      <!-- Passo 6: NCD × C -->
      <g class="pp-node" data-s="6">
        <path d="M200 430 V448" class="pp-arrow" marker-end="url(#arr_${svg.id})"/>
        <path d="M494 132 V150 Q552 150 552 200 V470 Q552 478 544 478 H358" class="pp-flow" marker-end="url(#arrO_${svg.id})"/>
        <rect x="24" y="452" width="330" height="60" rx="10" class="pp-box ncd"/>
        <text x="189" y="476" class="pp-title" style="font-size:14.5px">NCD → afinidade A_NCD · C(x, c)</text>
        <text x="189" y="496" class="pp-sub">ŝ(x, c) e re-ranking das classes Top-K</text>
        <rect x="370" y="488" width="166" height="28" rx="14" class="pp-badge"/>
        <text x="453" y="507" class="pp-badge-t">0 parâmetros treináveis</text>
      </g>`;
  }
  function setPipeline(svg, k) {
    $$(".pp-node", svg).forEach(g => {
      const s = +g.dataset.s;
      g.classList.toggle("pp-hidden", s > k);
      g.classList.toggle("pp-active", s === k);
      if (g.dataset.head) g.classList.toggle("pp-head-off", k >= 2);
    });
  }
  const PIPE_SHORT = [
    "Pipeline <span class='mono'>C × NCD</span>: do codificador à reponderação por compressão.",
    "<b>1.</b> Codificador <b>C</b> (<i>ViT+Jumbo</i>) já treinado produz as probabilidades <b>C(x,c)</b>.",
    "<b>2.</b> A <b>cabeça de classificação é desconectada</b> para expor o espaço latente; C(x,c) é preservado para o produto final.",
    "<b>3.</b> Extrai-se o vetor latente <b>z(x)</b> da consulta (e do banco de treino).",
    `<b>4.</b> <b>Discretização q(·) sem treino</b> (${DISCS.join(", ")}) gera <b>u = q(z(x))</b> e <b>v = q(z(nn<sub>c</sub>))</b> via <code>FAISS</code>.`,
    `<b>5.</b> <b>Compressor sem perdas</b> (${COMPRESSORS.slice(0, 3).join(", ")}, …) mede <b>Z(u)</b>, <b>Z(v)</b> e <b>Z(u ‖ v)</b>.`,
    "<b>6.</b> <b>NCD → afinidade A<sub>NCD</sub></b>, multiplicada por <b>C(x,c)</b> em <b>ŝ(x,c)</b>: <b>0 parâmetros treináveis adicionais</b>.",
  ];
  const PIPE_LONG = [
    "<h4>Visão geral</h4>Use os botões para percorrer o pipeline <b>C × NCD</b>. A ideia é substituir o comparador neural <b>S</b> do PCNN por uma medida de similaridade <b>livre de parâmetros</b> baseada em compressão.",
    "<h4>1 · Codificador C (ViT + Jumbo)</h4>O classificador C, treinado normalmente com entropia cruzada (com ou sem <code>mst</code>), recebe a micrografia x e produz <b>C(x,c)</b> para cada espécie. Essas probabilidades definem as classes Top-K e entram no produto final.",
    "<h4>2 · Remoção da cabeça</h4>A camada linear + softmax é <b>desconectada</b> apenas para leitura do espaço latente. Nenhum peso é alterado: não há ajuste fino nem nova rede, e C(x,c) continua disponível (seta laranja).",
    "<h4>3 · Vetor latente z(x)</h4>O vetor latente z(x) ∈ ℝ<sup>d</sup> (representação imediatamente anterior à cabeça) é extraído para a consulta e para todo o conjunto de treino, que forma o banco indexado pelo <code>FAISS</code> (L2).",
    `<h4>4 · Discretização q(·) + FAISS</h4>z(x) é convertido em sequência simbólica <b>u = q(z(x))</b> sem treino: <code>SAX</code>, <code>Uniform</code> ou <code>Ternary</code> (alfabetos de 3 a 64 símbolos). Para cada classe c do Top-K, o <code>FAISS</code> devolve o vizinho nn<sub>c</sub>, também discretizado em <b>v = q(z(nn<sub>c</sub>))</b>. Em vermelho: símbolos que diferem.`,
    `<h4>5 · Compressão sem perdas</h4>Calculam-se os tamanhos comprimidos em bytes Z(u), Z(v) e Z(u ‖ v) com compressores rápidos (${COMPRESSORS.join(", ")}). Sequências semelhantes comprimem melhor quando concatenadas.`,
    "<h4>6 · Produto de Especialistas (C × NCD)</h4>A distância de compressão normalizada NCD(x, nn) é mapeada na afinidade A<sub>NCD</sub>(x, nn<sub>c</sub>) ∈ (0, 1] (mapeamentos <code>exp</code> ou <code>linear</code>) e multiplicada por C(x,c): <b>ŝ(x,c) = C(x,c) · A<sub>NCD</sub>(x, nn<sub>c</sub>)</b>, com <b>0 parâmetros treináveis adicionais</b>.",
  ];

  /* ---------------------------------------------------------
     Navegação
     --------------------------------------------------------- */
  const slides = $$(".slide");
  const MAIN_COUNT = 5; // capa + 4 slides principais
  let cur = 0, step = 0;
  const steps = i => +slides[i].dataset.steps || 0;

  function hooks(i, k) {
    if (i === 3) {
      setPipeline($("#pipeSvg"), Math.min(k, 6));
      $("#pipeCaption").innerHTML = PIPE_SHORT[Math.min(k, 6)];
      const wrap = $(".results-wrap");
      if (k >= 7) {
        const regime = k >= 8 ? "mst" : "none";
        wrap.classList.add("show");
        if (wrap.dataset.regime !== regime) { wrap.dataset.regime = regime; s3Charts(regime); }
      } else { wrap.classList.remove("show"); wrap.dataset.regime = ""; }
    }
    if (i === 5) openTab(currentTab);
  }

  function render() {
    slides.forEach((s, i) => {
      s.classList.toggle("active", i === cur);
      s.classList.toggle("past", i < cur);
    });
    $$(".frag", slides[cur]).forEach(f => f.classList.toggle("visible", +f.dataset.step <= step));
    $$("[data-goto]").forEach(b => b.classList.toggle("active", +b.dataset.goto === cur && (b.classList.contains("nav-dot") || b.classList.contains("nav-appendix"))));
    const labels = ["Capa", "Slide 1/4 · Problema", "Slide 2/4 · Referências", "Slide 3/4 · Proposta", "Slide 4/4 · Conclusões", "Parte 5 · Apêndice"];
    const st = steps(cur);
    $("#slideLbl").textContent = labels[cur] + (st ? ` · passo ${step}/${st}` : "");
    const total = slides.slice(0, MAIN_COUNT).reduce((a, _s, i) => a + steps(i) + 1, 0);
    const done = cur < MAIN_COUNT ? slides.slice(0, cur).reduce((a, _s, i) => a + steps(i) + 1, 0) + step + 1 : total;
    $("#progressBar").style.width = `${(100 * done / total).toFixed(1)}%`;
    hooks(cur, step);
    if (location.hash !== `#${cur}`) history.replaceState(null, "", `#${cur}`);
  }
  function go(i, k = 0) { cur = Math.max(0, Math.min(slides.length - 1, i)); step = Math.max(0, Math.min(k, steps(cur))); render(); }
  function next() {
    if (cur === 5) return;
    if (step < steps(cur)) { step++; render(); }
    else if (cur < MAIN_COUNT - 1) go(cur + 1, 0);
  }
  function prev() {
    if (cur === 5) { go(4, steps(4)); return; }
    if (step > 0) { step--; render(); }
    else if (cur > 0) go(cur - 1, steps(cur - 1));
  }

  /* ---------------------------------------------------------
     Apêndice — abas e visualizações
     --------------------------------------------------------- */
  let currentTab = "a1";
  const built = {};
  function openTab(id) {
    currentTab = id;
    $$(".tab").forEach(t => t.classList.toggle("active", t.dataset.tab === id));
    $$(".tab-panel").forEach(p => p.classList.toggle("active", p.id === id));
    if (!built[id]) { built[id] = true; ({ a1: buildA1, a2: buildA2, a3: buildA3, a4: buildA4, a5: buildA5 })[id](); }
  }

  // Módulo 1 — Jumbo Token (Fuller et al., ICLR 2026 — Fig. 2 e Seção 3.2)
  function drawJumbo(Jn) {
    const svg = $("#jumboSvg");
    const jx = 28, jw = 248, px = 310, pw = 302;
    const subW = Math.floor((jw - (Jn - 1) * 6) / Jn);
    const patches = 5, pW = 46;
    svg.innerHTML = `
      <defs>
        <marker id="jArr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#8fa8c2"/></marker>
        <marker id="jArrO" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#ff8a1f"/></marker>
      </defs>
      <text x="320" y="22" class="pp-title">ViT + Jumbo Token (J = ${Jn} subtokens · bloco repetido L camadas)</text>

      <!-- Entrada -->
      <rect x="${jx}" y="38" width="${jw}" height="32" rx="6" class="sv-jumbo"/>
      <text x="${jx + jw / 2}" y="58" class="sv-t sv-tw">Token Jumbo · 1 × (${Jn} · D) [substitui CLS]</text>
      ${Array.from({ length: patches }, (_, i) => `<rect x="${px + i * 54}" y="42" width="${pW}" height="24" rx="4" fill="#1d3f66" stroke="#3b8fd9"/><text x="${px + i * 54 + pW / 2}" y="58" class="sv-t sv-small">p${i + 1}</text>`).join("")}
      <text x="${px + pw - 16}" y="58" class="sv-t sv-small">…</text>
      <text x="${px + pw / 2}" y="80" class="sv-t sv-small">N patch tokens (N × D)</text>

      <!-- Caixa tracejada L camadas -->
      <rect x="14" y="88" width="612" height="278" rx="12" fill="rgba(16,36,59,.35)" stroke="#355d87" stroke-dasharray="6 5"/>
      <text x="588" y="106" class="sv-t sv-small" style="fill:#8cc4f5;font-weight:700">× L camadas</text>

      <!-- Split nos canais -->
      <path d="M${jx + jw / 2} 70 V106" class="pp-arrow" style="stroke:#ff8a1f" marker-end="url(#jArrO)"/>
      <text x="${jx + jw / 2 + 8}" y="98" class="sv-t sv-small" style="text-anchor:start;fill:#ffb366;font-weight:700">Split (canais): 1×${Jn}D → ${Jn}×D</text>

      <!-- J subtokens + N patches concatenados na sequência -->
      ${Array.from({ length: Jn }, (_, i) => `<rect x="${jx + i * (subW + 6)}" y="112" width="${subW}" height="24" rx="4" class="sv-sub"/><text x="${jx + i * (subW + 6) + subW / 2}" y="128" class="sv-t sv-tw" style="font-size:10px">j${i + 1}</text>`).join("")}
      ${Array.from({ length: patches }, (_, i) => `<rect x="${px + i * 54}" y="112" width="${pW}" height="24" rx="4" fill="#1d3f66" stroke="#3b8fd9"/><text x="${px + i * 54 + pW / 2}" y="128" class="sv-t sv-small">p${i + 1}</text>`).join("")}
      <text x="292" y="128" class="sv-t" style="fill:#ffb366;font-weight:800">‖</text>

      <!-- MHSA -->
      <path d="M152 138 V156 M460 138 V156" class="pp-arrow" marker-end="url(#jArr)"/>
      <rect x="28" y="160" width="584" height="48" rx="8" class="sv-box" style="stroke:#3b8fd9;stroke-width:2"/>
      <text x="320" y="182" class="pp-title" style="font-size:15px">MHSA padrão — sequência (N + ${Jn}) × D</text>
      <text x="320" y="199" class="sv-t sv-small">autoatenção com largura uniforme D entre os ${Jn} subtokens Jumbo e os N patches</text>

      <!-- Separação + Concat nos canais -->
      <path d="M152 210 V234" class="pp-arrow" style="stroke:#ff8a1f" marker-end="url(#jArrO)"/>
      <text x="160" y="227" class="sv-t sv-small" style="text-anchor:start;fill:#ffb366;font-weight:700">Concat (canais): ${Jn}×D → 1×${Jn}D</text>
      <path d="M460 210 V284" class="pp-arrow" marker-end="url(#jArr)"/>

      <rect x="${jx}" y="238" width="${jw}" height="28" rx="5" class="sv-jumbo"/>
      <text x="${jx + jw / 2}" y="256" class="sv-t sv-tw">Token Jumbo reconstruído · 1 × (${Jn} · D)</text>
      <path d="M${jx + jw / 2} 266 V284" class="pp-arrow" style="stroke:#ff8a1f" marker-end="url(#jArrO)"/>

      <!-- FFNs separadas -->
      <rect x="${jx}" y="288" width="${jw}" height="64" rx="8" class="sv-ffn" style="stroke-width:2"/>
      <text x="${jx + jw / 2}" y="311" class="pp-title" style="font-size:14.5px">Jumbo FFN (largura ${Jn} · D)</text>
      <text x="${jx + jw / 2}" y="329" class="sv-t sv-small" style="fill:#ffd7ad">compartilhada entre todas as L camadas</text>
      <text x="${jx + jw / 2}" y="343" class="sv-t sv-small">(amplia capacidade global com pouca memória)</text>

      <rect x="${px}" y="288" width="${pw}" height="64" rx="8" fill="#132d4a" stroke="#3b8fd9" stroke-width="1.8"/>
      <text x="${px + pw / 2}" y="314" class="pp-title" style="font-size:14.5px">FFN padrão dos Patches (D)</text>
      <text x="${px + pw / 2}" y="334" class="sv-t sv-small">processa os N tokens locais independentemente</text>

      <!-- Saída e Cabeça de Classificação -->
      <path d="M152 354 V390" class="pp-arrow" style="stroke:#ff8a1f" marker-end="url(#jArrO)"/>
      <rect x="28" y="394" width="248" height="58" rx="8" fill="#173828" stroke="#3fbf6a" stroke-width="2"/>
      <text x="152" y="416" class="pp-title" style="font-size:14px">Vetor global final z ∈ ℝ^(${Jn}·D)</text>
      <text x="152" y="434" class="sv-t sv-small" style="fill:#9be5b2">extraído aqui para FAISS + NCD (cabeça removida)</text>

      <path d="M278 423 H342" class="pp-arrow" marker-end="url(#jArr)"/>
      <rect x="346" y="394" width="266" height="58" rx="8" class="sv-box" style="stroke:#e8665a;stroke-width:2"/>
      <text x="479" y="416" class="pp-title" style="font-size:14px">Cabeça de Classificação Linear</text>
      <text x="479" y="434" class="sv-t sv-small">ℝ^(${Jn}·D) → ℝ^C (logits → softmax C(x, c))</text>`;
  }
  function buildA1() {
    const sl = $("#jSlider");
    const upd = () => {
      const v = +sl.value;
      $("#jVal").textContent = v;
      $("#jWidthLbl").textContent = `${v} · D`;
      drawJumbo(v);
    };
    sl.addEventListener("input", upd); upd();
  }

  // Módulo 2 — FG-CCDB / MST (Zhao & Zhang, ICLR 2026 — Figs. 1–2 e Seções 3.1–3.2)
  function drawMstSvg() {
    const svg = $("#mstSvg");
    svg.innerHTML = `
      <defs>
        <marker id="mArr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#8fa8c2"/></marker>
        <marker id="mArrP" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#a77bd6"/></marker>
      </defs>
      <text x="320" y="22" class="pp-title">FG-CCDB / MST — Balanceamento sem Rótulos de Viés</text>

      <!-- Estágio 1: MST -->
      <rect x="16" y="36" width="608" height="172" rx="12" fill="rgba(21,48,80,.42)" stroke="#3b8fd9"/>
      <text x="30" y="56" class="sv-t" style="text-anchor:start;fill:#8cc4f5;font-weight:700;font-size:13.5px">Estágio 1 — MST (Exploração e Amplificação de Viés)</text>

      <rect x="28" y="72" width="110" height="58" rx="8" class="sv-box"/>
      <text x="83" y="95" class="pp-title" style="font-size:13.5px">Subconjunto γ</text>
      <text x="83" y="114" class="sv-t sv-small">γ = 10% de 𝒟</text>
      <path d="M140 101 H164" class="pp-arrow" marker-end="url(#mArr)"/>

      <rect x="168" y="72" width="120" height="58" rx="8" class="sv-box" style="stroke:#e8665a"/>
      <text x="228" y="95" class="pp-title" style="font-size:13.5px">f_θ1 (ERM)</text>
      <text x="228" y="114" class="sv-t sv-small">modelo enviesado</text>
      <path d="M290 101 H314" class="pp-arrow" marker-end="url(#mArr)"/>

      <rect x="318" y="72" width="142" height="58" rx="8" class="sv-box" style="stroke:#ff8a1f"/>
      <text x="389" y="92" class="pp-title" style="font-size:13px">Top β = 50% / classe</text>
      <text x="389" y="109" class="sv-t sv-small">maior confiança → 𝒟₁′</text>
      <text x="389" y="122" class="sv-t sv-small">(filtra minoritários)</text>
      <path d="M462 101 H486" class="pp-arrow" marker-end="url(#mArr)"/>

      <rect x="490" y="72" width="120" height="58" rx="8" class="sv-box" style="stroke:#a77bd6"/>
      <text x="550" y="95" class="pp-title" style="font-size:13.5px">f_θ2 em 𝒟₁′</text>
      <text x="550" y="114" class="sv-t sv-small">gera rótulos s</text>

      <text x="320" y="160" class="sv-t sv-small">f_θ2 sobreajusta aos atalhos majoritários e atribui a cada amostra (x, y) um rótulo de viés estimado s ∈ {1, …, C}</text>
      <path d="M550 132 V188 H320 V222" class="pp-arrow" style="stroke:#a77bd6" marker-end="url(#mArrP)"/>

      <!-- Estágio 2: Matriz de confusão e Pesos FG-CCDB -->
      <rect x="16" y="226" width="608" height="228" rx="12" fill="rgba(42,26,82,.32)" stroke="#a77bd6"/>
      <text x="30" y="246" class="sv-t" style="text-anchor:start;fill:#e0c7ff;font-weight:700;font-size:13.5px">Estágio 2 — Matriz de Confusão Dura M e Pesos FG-CCDB</text>

      <!-- Matriz 2x2 -->
      <g transform="translate(36,268)">
        <text x="80" y="-4" class="sv-t sv-small">rótulo de viés s</text>
        <text x="-8" y="68" class="sv-t sv-small" transform="rotate(-90 -8 68)">classe real y</text>
        <rect x="14" y="8" width="132" height="112" rx="6" class="sv-box"/>
        <rect x="20" y="14" width="56" height="46" rx="4" fill="rgba(63,191,106,.75)"/>
        <text x="48" y="34" class="sv-t sv-tw" style="font-size:11px">M₁₁</text>
        <text x="48" y="49" class="sv-t sv-tw" style="font-size:9.5px">alinhado</text>
        <rect x="84" y="14" width="56" height="46" rx="4" fill="rgba(232,102,90,.75)"/>
        <text x="112" y="34" class="sv-t sv-tw" style="font-size:11px">M₁₂</text>
        <text x="112" y="49" class="sv-t sv-tw" style="font-size:9.5px">conflito</text>
        <rect x="20" y="68" width="56" height="46" rx="4" fill="rgba(232,102,90,.75)"/>
        <text x="48" y="88" class="sv-t sv-tw" style="font-size:11px">M₂₁</text>
        <text x="48" y="103" class="sv-t sv-tw" style="font-size:9.5px">conflito</text>
        <rect x="84" y="68" width="56" height="46" rx="4" fill="rgba(63,191,106,.75)"/>
        <text x="112" y="88" class="sv-t sv-tw" style="font-size:11px">M₂₂</text>
        <text x="112" y="103" class="sv-t sv-tw" style="font-size:9.5px">alinhado</text>
        <text x="80" y="138" class="sv-t sv-small">M ∈ ℝ^(C×C) de modos (s, y)</text>
      </g>

      <path d="M190 330 H218" class="pp-arrow" style="stroke:#a77bd6" marker-end="url(#mArrP)"/>

      <!-- Distribuições -->
      <rect x="222" y="268" width="186" height="122" rx="8" class="sv-box"/>
      <text x="315" y="290" class="pp-title" style="font-size:13.5px">Distribuições Discretas</text>
      <text x="315" y="314" class="sv-t" style="font-family:monospace;fill:#ffd7ad">J_{i,j} = M_{i,j} / N</text>
      <text x="315" y="338" class="sv-t" style="font-family:monospace;fill:#cfe0f2">P_{:,j} = J_{:,j} / Σ_k J_{k,j}</text>
      <text x="315" y="362" class="sv-t" style="font-family:monospace;fill:#cfe0f2">q_i = Σ_j J_{i,j}</text>
      <text x="315" y="381" class="sv-t sv-small">conjunta, condicional e marginal</text>

      <path d="M410 330 H434" class="pp-arrow" style="stroke:#a77bd6" marker-end="url(#mArrP)"/>

      <!-- Pesos e Amostrador -->
      <rect x="438" y="268" width="172" height="122" rx="8" class="sv-box" style="stroke:#ff8a1f;stroke-width:2"/>
      <text x="524" y="290" class="pp-title" style="font-size:13.5px">Pesos FG-CCDB</text>
      <text x="524" y="316" class="sv-t" style="font-family:monospace;fill:#ffb366">W_{i,j} = q_i / P_{i,j}</text>
      <text x="524" y="340" class="sv-t" style="font-family:monospace;fill:#ffb366">w_{i,j} = W_{i,j} / M_{i,j}</text>
      <rect x="452" y="356" width="144" height="24" rx="5" fill="#2a1c0e" stroke="#ff8a1f"/>
      <text x="524" y="372" class="sv-t sv-small" style="fill:#ffd7ad;font-weight:700">WeightedRandomSampler</text>

      <text x="320" y="432" class="sv-t sv-small">Diagonal = modos majoritários alinhados ao viés · Fora da diagonal = modos minoritários superamostrados no treino final</text>`;
  }
  function buildA2() {
    drawMstSvg();
    const cases = ["pico", "tiny"];
    makeChart("chartMstClass", {
      type: "bar",
      data: {
        labels: cases.map(s => `Jumbo-${SIZE_LABEL[s]} (C × NCD)`),
        datasets: [
          { label: "A. fraterculus (none)", backgroundColor: "rgba(224,179,65,.40)", borderColor: AF, borderWidth: 2, data: cases.map(s => J("none", s, "CxNCD").acc_af) },
          { label: "A. fraterculus (mst)", backgroundColor: AF, borderColor: "#0b1f33", borderWidth: 1, data: cases.map(s => J("mst", s, "CxNCD").acc_af) },
          { label: "C. capitata (none)", backgroundColor: "rgba(79,195,200,.40)", borderColor: CC, borderWidth: 2, data: cases.map(s => J("none", s, "CxNCD").acc_cc) },
          { label: "C. capitata (mst)", backgroundColor: CC, borderColor: "#0b1f33", borderWidth: 1, data: cases.map(s => J("mst", s, "CxNCD").acc_cc) },
        ],
      },
      options: baseOpts({
        scales: { y: { min: 60, max: 108, title: { display: true, text: "Acurácia por espécie (%)" }, ticks: { stepSize: 10, callback: v => v <= 100 ? v : "" } } },
        plugins: {
          legend: { position: "top", labels: { font: { size: 11 }, padding: 8 } },
          title: { display: true, text: "Efeito real de mst vs. none (2 casos representativos · CSV)", font: { size: 13.5 } },
          tooltip: { callbacks: { label: c => `${c.dataset.label}: ${pct(c.raw)}` } },
          valueLabels: { enabled: true, size: 10.5, format: v => nf(v, 1) },
        },
      }),
    });
    const pC0 = J("none", "pico", "C").acc1, pC1 = J("mst", "pico", "C").acc1;
    const tC0 = J("none", "tiny", "C").acc1, tC1 = J("mst", "tiny", "C").acc1;
    $("#mstNote").innerHTML = `Base C (Top-1, <code>none → mst</code>): <strong>Jumbo-Pico</strong> ${pct(pC0, 1)} → ${pct(pC1, 1)} · <strong>Jumbo-Tiny</strong> ${pct(tC0, 1)} → ${pct(tC1, 1)}. O <code>mst</code> eleva <em>C. capitata</em> (${range(M.mstAccCC, v => pct(v, 1))}), mas penaliza <em>A. fraterculus</em> e a base C neste acervo pequeno.`;
  }

  // Módulo 3 — PCNN + FAISS + Comparador S (Nguyen et al., ICLR 2026 — Figs. 2, 3 e 4)
  function drawPcnnSvg() {
    const svg = $("#pcnnSvg");
    svg.innerHTML = `
      <defs>
        <marker id="pArr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#8fa8c2"/></marker>
        <marker id="pArrP" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#a77bd6"/></marker>
      </defs>
      <text x="320" y="22" class="pp-title">PCNN — Recuperação FAISS + Comparador Neural S</text>

      <!-- Fluxo superior: C + FAISS -->
      <rect x="20" y="40" width="76" height="52" rx="8" class="sv-box"/>
      <text x="58" y="63" class="pp-title" style="font-size:13.5px">Consulta</text>
      <text x="58" y="80" class="sv-t sv-small">imagem x</text>
      <path d="M98 66 H122" class="pp-arrow" marker-end="url(#pArr)"/>

      <rect x="126" y="40" width="128" height="52" rx="8" class="sv-box" style="stroke:#3b8fd9"/>
      <text x="190" y="61" class="pp-title" style="font-size:13px">Classificador C</text>
      <text x="190" y="78" class="sv-t sv-small">congelado → Top-K</text>
      <path d="M256 66 H282" class="pp-arrow" marker-end="url(#pArr)"/>

      <rect x="286" y="40" width="166" height="52" rx="8" class="sv-box" style="stroke:#4fc3c8;stroke-width:2"/>
      <text x="369" y="61" class="pp-title" style="font-size:13px">FAISS (IndexFlatL2)</text>
      <text x="369" y="78" class="sv-t sv-small">busca L2 → vizinho nn_c</text>
      <path d="M454 66 H480" class="pp-arrow" marker-end="url(#pArr)"/>

      <rect x="484" y="40" width="136" height="52" rx="8" class="sv-box" style="stroke:#ff8a1f"/>
      <text x="552" y="61" class="pp-title" style="font-size:13px">Produto C × S</text>
      <text x="552" y="78" class="sv-t sv-small">re-ranking + XAI</text>

      <!-- Comparador Neural S (CrossViT) -->
      <rect x="20" y="114" width="600" height="190" rx="12" fill="rgba(42,26,82,.34)" stroke="#a77bd6" stroke-width="1.8"/>
      <text x="34" y="135" class="sv-t" style="text-anchor:start;fill:#e0c7ff;font-weight:700;font-size:13.5px">Comparador Neural S(x, nn_c) — Arquitetura estilo CrossViT (Fig. 3)</text>

      <rect x="34" y="152" width="70" height="44" rx="6" class="sv-box"/><text x="69" y="178" class="sv-t">x</text>
      <rect x="34" y="210" width="70" height="44" rx="6" class="sv-box" style="stroke:#4fc3c8"/><text x="69" y="236" class="sv-t">nn_c</text>
      <path d="M106 174 H126 M106 232 H126" class="pp-arrow" marker-end="url(#pArr)"/>

      <rect x="130" y="152" width="84" height="44" rx="6" class="sv-box"/><text x="172" y="172" class="sv-t">extrator f</text><text x="172" y="187" class="sv-t sv-small">patches</text>
      <rect x="130" y="210" width="84" height="44" rx="6" class="sv-box"/><text x="172" y="230" class="sv-t">extrator f</text><text x="172" y="245" class="sv-t sv-small">patches</text>
      <path d="M216 174 H236 M216 232 H236" class="pp-arrow" marker-end="url(#pArr)"/>

      <rect x="240" y="152" width="76" height="44" rx="6" class="sv-box" style="stroke:#3b8fd9"/><text x="278" y="178" class="sv-t">MHSA</text>
      <rect x="240" y="210" width="76" height="44" rx="6" class="sv-box" style="stroke:#3b8fd9"/><text x="278" y="236" class="sv-t">MHSA</text>
      <path d="M318 174 H340 M318 232 H340" class="pp-arrow" marker-end="url(#pArr)"/>

      <rect x="344" y="162" width="106" height="82" rx="8" class="sv-box" style="stroke:#a77bd6;stroke-width:2"/>
      <text x="397" y="198" class="pp-title" style="font-size:13px">Cross-</text>
      <text x="397" y="215" class="pp-title" style="font-size:13px">Attention</text>
      <text x="397" y="232" class="sv-t sv-small">troca CLS ↔ patch</text>
      <path d="M452 203 H474" class="pp-arrow" style="stroke:#a77bd6" marker-end="url(#pArrP)"/>

      <rect x="478" y="162" width="128" height="82" rx="8" class="sv-box" style="stroke:#ff8a1f"/>
      <text x="542" y="188" class="pp-title" style="font-size:13px">MLP (4 camadas)</text>
      <text x="542" y="206" class="sv-t sv-small">+ sigmoide</text>
      <text x="542" y="228" class="sv-t" style="fill:#ffb366;font-weight:700">S(x, nn_c) ∈ [0, 1]</text>
      <path d="M552 160 V96" class="pp-arrow" style="stroke:#ff8a1f" marker-end="url(#pArr)"/>

      <text x="320" y="286" class="sv-t sv-small">Inferência par-a-par para cada classe candidata Top-K: exige passos neurais completos por vizinho</text>

      <!-- Treinamento Contrastivo (Fig. 4) -->
      <rect x="20" y="322" width="600" height="132" rx="12" fill="rgba(16,36,59,.55)" stroke="#24476d"/>
      <text x="34" y="344" class="sv-t" style="text-anchor:start;fill:#ffd7ad;font-weight:700;font-size:13.5px">Treinamento Contrastivo de S (Fig. 4 — entropia cruzada binária)</text>

      <rect x="36" y="360" width="268" height="76" rx="8" fill="rgba(63,191,106,.14)" stroke="#3fbf6a"/>
      <text x="170" y="382" class="pp-title" style="font-size:13.5px;fill:#9be5b2">Pares Positivos {(x, nn⁺)}</text>
      <text x="170" y="402" class="sv-t sv-small">Q vizinhos mais próximos da mesma classe real</text>
      <text x="170" y="420" class="sv-t sv-small">alvo = 1 (mesma espécie)</text>

      <rect x="336" y="360" width="268" height="76" rx="8" fill="rgba(232,102,90,.14)" stroke="#e8665a"/>
      <text x="470" y="382" class="pp-title" style="font-size:13.5px;fill:#f7a79f">Hard Negatives {(x, nn⁻)}</text>
      <text x="470" y="402" class="sv-t sv-small">vizinhos das classes erradas no Top-Q de C(x)</text>
      <text x="470" y="420" class="sv-t sv-small">alvo = 0 (confusões difíceis) · exige ajuste fino</text>`;
  }
  function buildA3() {
    drawPcnnSvg();
    const cases = ["pico", "nano", "tiny"];
    const ms = ["C", "CxS_frozen", "CxS_finetuned"];
    makeChart("chartCost", {
      type: "bar",
      data: {
        labels: cases.map(s => `Jumbo-${SIZE_LABEL[s]} (none)`),
        datasets: ms.map(m => ({
          label: M_LABEL[m], backgroundColor: M_COLOR[m], borderColor: "#0b1f33", borderWidth: 1,
          data: cases.map(s => J("none", s, m).acc1),
        })),
      },
      options: baseOpts({
        scales: { y: { min: 75, max: 105, title: { display: true, text: "Acurácia Top-1 (%)" }, ticks: { stepSize: 5, callback: v => v <= 100 ? v : "" } } },
        plugins: {
          legend: { position: "top", labels: { font: { size: 11.5 }, padding: 10 } },
          title: { display: true, text: "Ganho de S_finetuned vs. custo (Jumbo · Scratch · Segmented)", font: { size: 13.5 } },
          tooltip: {
            callbacks: {
              label: c => {
                const r = J("none", cases[c.dataIndex], ms[c.datasetIndex]);
                const tm = r.pcnn_seconds != null ? ` · tempo: ${sec(r.pcnn_seconds)}` : "";
                return `${c.dataset.label}: ${pct(c.raw)}${tm}`;
              },
            },
          },
          valueLabels: { enabled: true, size: 10.5, format: v => nf(v, 1) },
        },
      }),
    });
    const ftAll = BEST.filter(r => r.data_mode === "Segmented" && r.arch === "jumbo" && r.training_regime === "Scratch" && r.method === "CxS_finetuned").map(r => r.pcnn_seconds);
    $("#pcnnNote").innerHTML = `<code>S_finetuned</code> atinge ${pct(J("none", "nano", "CxS_finetuned").acc1)}–${pct(J("none", "pico", "CxS_finetuned").acc1)} em <code>none</code> (e até ${pct(J("mst", "tiny", "CxS_finetuned").acc1)} em <code>tiny/mst</code>), mas exige treino contrastivo e <strong>${range(ftAll, sec)}</strong> de re-ranking (busca FAISS isolada: ${range(M.knnTimes, v => sec(v, 4))}).`;
  }

  // Módulo 4 — Proposta C × NCD (presentado.pdf)
  let extStep = 0, extTimer = null;
  function setExt(k) {
    extStep = Math.max(0, Math.min(6, k));
    setPipeline($("#pipeSvgExt"), extStep);
    $("#extExplain").innerHTML = PIPE_LONG[extStep];
    $("#extStepLbl").textContent = `Passo ${extStep}/6`;
  }
  function buildA4() {
    buildPipeline($("#pipeSvgExt"));
    setExt(6);
    $("#extPrev").onclick = () => { stopExt(); setExt(extStep - 1); };
    $("#extNext").onclick = () => { stopExt(); setExt(extStep + 1); };
    $("#extPlay").onclick = () => {
      if (extTimer) { stopExt(); return; }
      if (extStep >= 6) setExt(0);
      $("#extPlay").textContent = "⏸ Pausar";
      extTimer = setInterval(() => { if (extStep >= 6) stopExt(); else setExt(extStep + 1); }, 2200);
    };

    const cases = ["pico", "tiny"];
    const msAcc = ["C", "CxS_frozen", "CxS_finetuned", "CxNCD"];
    makeChart("chartPropAcc", {
      type: "bar",
      data: {
        labels: cases.map(s => `Jumbo-${SIZE_LABEL[s]}`),
        datasets: msAcc.map(m => ({
          label: M_LABEL[m].replace(" (proposto)", ""), backgroundColor: M_COLOR[m], borderColor: "#0b1f33", borderWidth: 1,
          data: cases.map(s => J("none", s, m).acc1),
        })),
      },
      options: baseOpts({
        scales: { y: { min: 78, max: 104, title: { display: true, text: "Top-1 (%)" }, ticks: { stepSize: 5, callback: v => v <= 100 ? v : "" } } },
        plugins: {
          legend: { position: "top", labels: { font: { size: 10.5 }, boxWidth: 10, padding: 6 } },
          title: { display: true, text: "Acurácia Top-1 (none · Segmented)", font: { size: 13 } },
          tooltip: { callbacks: { label: c => `${c.dataset.label}: ${pct(c.raw)}` } },
          valueLabels: { enabled: true, size: 10, format: v => nf(v, 1) },
        },
      }),
    });

    const msLat = ["CxS_frozen", "CxS_finetuned", "CxNCD"];
    makeChart("chartPropLat", {
      type: "bar",
      data: {
        labels: cases.map(s => `Jumbo-${SIZE_LABEL[s]}`),
        datasets: msLat.map(m => ({
          label: M_LABEL[m].replace(" (proposto)", ""), backgroundColor: M_COLOR[m], borderColor: "#0b1f33", borderWidth: 1,
          data: cases.map(s => J("none", s, m).pcnn_seconds),
        })),
      },
      options: baseOpts({
        scales: { y: { type: "logarithmic", min: 0.02, max: 15, title: { display: true, text: "Tempo (s, log)" }, ticks: { callback: v => [0.04, 0.1, 0.5, 1, 5, 10].includes(+v) ? nf(v, v < 1 ? 2 : 0) : "" } } },
        plugins: {
          legend: { position: "top", labels: { font: { size: 10.5 }, boxWidth: 10, padding: 6 } },
          title: { display: true, text: "Latência de re-ranking (s)", font: { size: 13 } },
          tooltip: { callbacks: { label: c => `${c.dataset.label}: ${sec(c.raw)}` } },
          valueLabels: { enabled: true, size: 10, format: v => nf(v, 2) },
        },
      }),
    });
  }
  function stopExt() { clearInterval(extTimer); extTimer = null; const b = $("#extPlay"); if (b) b.textContent = "▶ Reproduzir"; }

  // Dados — explorador dos CSVs
  let sortKey = null, sortAsc = true;
  function buildA5() {
    $("#dsSel").onchange = drawTable;
    $("#dsFilter").oninput = drawTable;
    drawTable();
  }
  function drawTable() {
    const ds = $("#dsSel").value === "top3" ? TOP3 : BEST;
    const terms = $("#dsFilter").value.toLowerCase().split(/\s+/).filter(Boolean);
    let rows = ds.filter(r => { const s = Object.values(r).join(" ").toLowerCase(); return terms.every(t => s.includes(t)); });
    const cols = ["data_mode", "arch", "training_regime", "sampling", "size", "method", "run_name", "acc1", "acc_af", "acc_cc", "delta_vs_classifier", "delta_vs_knn", "knn_seconds", "pcnn_seconds"];
    if (sortKey) rows = rows.slice().sort((a, b) => { const x = a[sortKey], y = b[sortKey]; if (x == null) return 1; if (y == null) return -1; return (x > y ? 1 : x < y ? -1 : 0) * (sortAsc ? 1 : -1); });
    const fmt = (c, v) => v == null ? "" : typeof v === "number" ? (c.includes("seconds") ? nf(v, 4) : nf(v, 2)) : v;
    $("#dsTable").innerHTML = `<table class="data"><thead><tr>${cols.map(c => `<th data-k="${c}">${c}${sortKey === c ? (sortAsc ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead><tbody>${rows.map(r => `<tr>${cols.map(c => `<td class="${r.method === "CxNCD" && c === "acc1" ? "ncd" : ""}">${fmt(c, r[c])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    $("#dsCount").textContent = `${rows.length} de ${ds.length} linhas`;
    $$("#dsTable th").forEach(th => th.onclick = () => { const k = th.dataset.k; sortAsc = sortKey === k ? !sortAsc : true; sortKey = k; drawTable(); });
  }

  /* ---------------------------------------------------------
     Escala do palco, cronômetro, foto, eventos
     --------------------------------------------------------- */
  function fit() {
    const deck = $("#deck");
    const s = Math.min(deck.clientWidth / 1600, deck.clientHeight / 900);
    $("#stage").style.transform = `scale(${s})`;
  }

  let tLeft = 300, tRun = false, tInt = null;
  function drawTimer() {
    const el = $("#timer");
    const a = Math.abs(tLeft);
    el.textContent = `${tLeft < 0 ? "-" : ""}${String(Math.floor(a / 60)).padStart(2, "0")}:${String(a % 60).padStart(2, "0")}`;
    el.classList.toggle("running", tRun && tLeft >= 0);
    el.classList.toggle("over", tLeft < 0);
  }
  function toggleTimer() {
    tRun = !tRun;
    clearInterval(tInt);
    if (tRun) tInt = setInterval(() => { tLeft--; drawTimer(); }, 1000);
    drawTimer();
  }
  function resetTimer() { tRun = false; clearInterval(tInt); tLeft = 300; drawTimer(); }

  function setupPhoto() {
    const img = $("#photoImg"), frame = $("#photoFrame");
    let triedOriginal = false;
    img.addEventListener("error", () => {
      if (!triedOriginal) { triedOriginal = true; img.src = "assets/foto_microscopio.jpg"; }
      else frame.classList.add("missing");
    });
  }

  function init() {
    computeMetrics();
    initChartDefaults();
    buildPipeline($("#pipeSvg"));
    setupPhoto();
    fit();
    window.addEventListener("resize", fit);

    document.addEventListener("keydown", e => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
      if (e.key === " " || e.key === "ArrowRight" || e.key === "PageDown") { e.preventDefault(); next(); }
      else if (e.key === "ArrowLeft" || e.key === "PageUp" || e.key === "Backspace") { e.preventDefault(); prev(); }
      else if (e.key === "Home") go(0);
      else if (e.key === "End") go(4, steps(4));
      else if (e.key === "Escape" && cur === 5) go(4, steps(4));
      else if (e.key.toLowerCase() === "a") go(5);
      else if (e.key.toLowerCase() === "f") toggleFull();
      else if (e.key.toLowerCase() === "t") resetTimer();
      else if (/^[0-5]$/.test(e.key)) go(+e.key);
    });
    $("#stage").addEventListener("click", e => {
      if (cur === 5) return;
      if (e.target.closest("button, a, input, select, canvas, .tab-panel")) return;
      next();
    });
    $$("[data-goto]").forEach(b => b.addEventListener("click", e => { e.stopPropagation(); const i = +b.dataset.goto; go(i, i === 4 && cur === 5 ? steps(4) : 0); }));
    $$(".tab").forEach(t => t.addEventListener("click", () => openTab(t.dataset.tab)));
    $("#btnNext").onclick = next;
    $("#btnPrev").onclick = prev;
    $("#btnFull").onclick = toggleFull;
    $("#timer").onclick = toggleTimer;
    drawTimer();

    const h = parseInt(location.hash.slice(1), 10);
    go(isNaN(h) ? 0 : h, 0);
  }
  function toggleFull() {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
    else document.exitFullscreen?.();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
