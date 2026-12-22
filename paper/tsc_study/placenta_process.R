library(Matrix)
library(edgeR)
library(Seurat)

## t0 data
matrix.su_T0_500g_harmony_3432 <- readRDS(
  "matrix.su_T0_500g_harmony_3432"
)

DimPlot(matrix.su_T0_500g_harmony_3432, reduction = "umap")

raw_t0 <- GetAssayData(matrix.su_T0_500g_harmony_3432, layer = "counts")

# Transpose so it is (Cells x Genes) to match your Python script logic
raw_counts_matrix <- as.matrix(t(raw_t0))
write.csv(raw_counts_matrix, "placenta_t0_3432_counts.csv", row.names = TRUE)

clusters_df <- data.frame(
  cell_id    = colnames(matrix.su_T0_500g_harmony_3432),
  cluster_id = matrix.su_T0_500g_harmony_3432$SCT_snn_res.0.4,
  batch_id = matrix.su_T0_500g_harmony_3432$Batch,
  subbatch_id = matrix.su_T0_500g_harmony_3432$orig.ident
)

# Save
write.csv(clusters_df, file = "placenta_t0_3432_clusters.csv", row.names = FALSE)


library(edgeR)
dge <- DGEList(counts = raw_t0)
dge <- calcNormFactors(dge, method = "TMM")
dge$samples$norm.factors
effective_lib_size <- dge$samples$lib.size * dge$samples$norm.factors

df <- data.frame(
  cell_id = colnames(raw_t0),
  tmm_lib_size = effective_lib_size
)

write.csv(df, "placenta_t0_3432_tmm_effective_library_sizes.csv", row.names = FALSE)

dge <- estimateDisp(dge)
dge$tagwise.dispersion

disp_df <- data.frame(
  gene = rownames(dge),
  dispersion = dge$tagwise.dispersion
)

write.csv(disp_df, "placenta_t0_3432_edgeR_tagwise_dispersion.csv", row.names = FALSE)

# Inhibit data
set.seed(42) # Ensure reproducible downsampling
harmony_500g_matrix.su_I <- readRDS(
  "harmony_500g_matrix.su_I.rds"
)


inhibit_new <- harmony_500g_matrix.su_I

# 1. Find top 5,000 HVGs (no cluster removal this time)
inhibit_new <- FindVariableFeatures(inhibit_new, selection.method = "vst", nfeatures = 5000)
hvg_names <- VariableFeatures(inhibit_new)
raw_counts <- GetAssayData(inhibit_new, layer = "counts")[hvg_names, ]

# NOTE: adjust "seurat_clusters" below if your cluster labels live in a
# differently-named metadata column (e.g. from a custom FindClusters run)
true_labels_vector <- inhibit_new$seurat_clusters

print(dim(raw_counts))
print("Cluster sizes:")
print(table(true_labels_vector))


export_dir <- "~/Documents/PhDWork/MNBFA/Sec3_real/harmony_500g_processed/"
if (!dir.exists(export_dir)) dir.create(export_dir, recursive = TRUE)


writeMM(obj = raw_counts, file = paste0(export_dir, "matrix.mtx"))

genes_df <- data.frame(ensembl = rownames(raw_counts), symbol = rownames(raw_counts))
write.table(genes_df, file = paste0(export_dir, "genes.tsv"),
            col.names = FALSE, row.names = FALSE, quote = FALSE, sep = "\t")
write.table(colnames(raw_counts), file = paste0(export_dir, "barcodes.tsv"),
            col.names = FALSE, row.names = FALSE, quote = FALSE)

message("Saved filtered 5k variable-gene counts to MTX format.")


clusters_df <- data.frame(
  cell_id = colnames(inhibit_new),
  cluster = true_labels_vector
)
write.csv(clusters_df, paste0(export_dir, "harmony_500g_clusters.csv"), row.names = FALSE)
message("Saved cluster labels.")

# Sparse library size calculation
library(scuttle)
library(scran)

all_genes_counts <- GetAssayData(inhibit_new, layer = "counts")
message("Sparse matrix footprint: ", paste(dim(all_genes_counts), collapse = " x "))

message("Computing sparse-native library size factors manually...")
raw_lib_sizes <- Matrix::colSums(all_genes_counts)
size_factors  <- raw_lib_sizes / mean(raw_lib_sizes) # Centered around 1.0

tmm_lib_sizes <- data.frame(
  cell_id      = colnames(inhibit_new),
  tmm_lib_size = size_factors
)

write.csv(tmm_lib_sizes, paste0(export_dir, "harmony_500g_tmm_effective_library_sizes.csv"), row.names = FALSE)
message("Saved full footprint TMM sizes!")


n_cells_to_sample <- min(5000, ncol(raw_counts)) # guard in case fewer than 5000 cells exist
sampled_cell_indices <- sample(seq_len(ncol(raw_counts)), size = n_cells_to_sample, replace = FALSE)
counts_subset <- raw_counts[, sampled_cell_indices]

dge_subset <- DGEList(counts = counts_subset)
dge_subset$samples$lib.size <- raw_lib_sizes[sampled_cell_indices]
dge_subset$samples$norm.factors <- size_factors[sampled_cell_indices]

message("Estimating common, trended, and tagwise dispersions on subset...")
dge_subset <- estimateDisp(dge_subset)

dispersion_df <- data.frame(
  gene = rownames(raw_counts),
  dispersion = dge_subset$tagwise.dispersion
)

write.csv(dispersion_df, paste0(export_dir, "harmony_500g_edgeR_tagwise_dispersion.csv"), row.names = FALSE)
message("Finished dispersion estimation successfully!")