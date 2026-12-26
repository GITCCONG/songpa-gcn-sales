# 점포 특성 테이블을 로그 변환판과 z-score 표준화판으로 내보낸다.
# 사용법: Rscript log_zscore.R <final_merged_data.csv> <출력 폴더>
# z-score판은 실험 5(표준화 모형)와 analysis/lasso_hh_vs_lh.py의 입력으로 쓴다.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: Rscript log_zscore.R <input.csv> <out_dir>")
fd <- read.csv(args[1])
out_dir <- args[2]

features <- c(
  "n_cluster_shop", "busi_month_this_year", "business_day",
  "nearest_POI_dist_km", "num_POI_1km",
  "POI_I56_store_cnt_1km_mean", "POI_G47_store_cnt_1km_mean",
  "POI_I56_sales_ave_1km_mean", "POI_G47_sales_ave_1km_mean",
  "tot_pop_all_cnt_900m", "reside_prpos_ar_900m",
  "closed_stor_cnt_300m", "olnlp_val_300m",
  "era_bild_yy35_above_co_300m", "era_bild_yy9_below_co_300m",
  "weekday_500m_total_alight", "weekday_500m_travel_time_q25_min",
  "P_cnt_300m", "Q_cnt_300m",
  "NEAR_DIST2", "BDI_Simpson", "past_monthly_sales"
)
cols <- intersect(features, colnames(fd))
missing <- setdiff(features, cols)
if (length(missing) > 0) message("없는 열: ", paste(missing, collapse = ", "))

# 로그 변환판
log_data <- as.data.frame(lapply(fd[, cols, drop = FALSE], log1p))
colnames(log_data) <- paste0("log_", cols)
write.csv(cbind(NAME = fd$NAME, log_data),
          file.path(out_dir, "features_log.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")

# z-score판
z_data <- as.data.frame(scale(fd[, cols, drop = FALSE]))
write.csv(cbind(NAME = fd$NAME, z_data),
          file.path(out_dir, "features_zscore.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
