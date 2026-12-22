## ──────────────────────────────────────────────────────────────────────────
## supp_batch_correction.R  - Creates supplementary plot comparing batch/library batch correction for Inhibit at K=17
## ──────────────────────────────────────────────────────────────────────────
library(Seurat); library(dplyr); library(ggplot2); library(ggrastr)
library(ggrepel); library(patchwork); library(Polychrome)

obj_path  <- "harmony_500g_matrix.su_I.rds"

lat_lib   <- "scflame_latents_eii_gmm_rep4_inhibit.csv"   # library-corrected, K = 17
alloc_lib <- "scflame_alloc_eii_gmm_rep4_inhibit.csv"
lat_bat   <- "scflame_latents_eii_gmm_rep2_inhibitbatch.csv"      # Batch-corrected, K = 17
alloc_bat <- "scflame_alloc_eii_gmm_rep2_inhibitbatch.csv"

ages_show <- c(0, 24, 48)
out_file  <- "supp_batch_correction.svg"

obj <- readRDS(obj_path)

add_scflame <- function(obj, lat_csv, alloc_csv, key, name) {
  lat <- as.matrix(read.csv(lat_csv))
  stopifnot(nrow(lat) == ncol(obj))                 # same cells, same order
  colnames(lat) <- paste0("latent_", seq_len(ncol(lat)))
  rownames(lat) <- colnames(obj)
  obj[[name]] <- CreateDimReducObject(embeddings = lat, key = key,
                                      assay = DefaultAssay(obj))
  obj <- RunUMAP(obj, reduction = name, dims = 1:ncol(lat),
                 reduction.name = paste0(name, "_umap"), verbose = FALSE)
  obj[[paste0("cl_", name)]] <- as.character(read.csv(alloc_csv)$cluster)
  obj
}

obj <- add_scflame(obj, lat_lib, alloc_lib, "LATLIB_", "lat_lib")
obj <- add_scflame(obj, lat_bat, alloc_bat, "LATBAT_", "lat_bat")

md <- obj@meta.data
df <- tibble(
  cell    = rownames(md),
  l1 = Embeddings(obj, "lat_lib_umap")[, 1], l2 = Embeddings(obj, "lat_lib_umap")[, 2],
  b1 = Embeddings(obj, "lat_bat_umap")[, 1], b2 = Embeddings(obj, "lat_bat_umap")[, 2],
  k_lib = md$cl_lat_lib, k_bat = md$cl_lat_bat,
  lib   = as.character(md$orig.ident),
  age   = md$Age
)

## ── Style ─────────────────────────────────────────────────────────────────
theme_umap <- theme_classic(base_size = 5.5) +
  theme(axis.line = element_blank(), axis.ticks = element_blank(),
        axis.text = element_blank(), axis.title = element_blank(),
        plot.title = element_text(size = 5.5, hjust = 0.5),
        legend.text = element_text(size = 4.2), legend.title = element_blank(),
        legend.key.size = unit(1.4, "mm"), legend.margin = margin(0, 0, 0, 0),
        plot.margin = margin(1, 1, 3, 3))

axis_arrows <- function(d, x, y, lab = "scF UMAP", frac = 0.12) {
  xr <- range(d[[x]]); yr <- range(d[[y]])
  x0 <- xr[1] - 0.02 * diff(xr); y0 <- yr[1] - 0.02 * diff(yr)
  ar <- arrow(length = unit(0.7, "mm"), type = "closed")
  list(annotate("segment", x = x0, xend = x0 + frac * diff(xr), y = y0, yend = y0,
                linewidth = 0.25, arrow = ar),
       annotate("segment", x = x0, xend = x0, y = y0, yend = y0 + frac * diff(yr),
                linewidth = 0.25, arrow = ar),
       annotate("text", x = x0, y = y0 - 0.04 * diff(yr), label = paste0(lab, "1"),
                hjust = 0, vjust = 1, size = 4 / .pt),
       annotate("text", x = x0 - 0.04 * diff(xr), y = y0, label = paste0(lab, "2"),
                angle = 90, hjust = 0, vjust = 0, size = 4 / .pt),
       coord_cartesian(clip = "off"))
}

distinct_cols <- function(v) {
  lv <- names(sort(table(as.character(v)), decreasing = TRUE))
  pool <- unname(Polychrome::palette36.colors(36))[-(1:2)]
  neon <- c("#FE00FA", "#16FF32", "#1CFFCE", "#FC1CBF", "#FA0087", "#AAF400", "#2ED9FF")
  pool <- c(setdiff(pool, neon), intersect(pool, neon))
  setNames(pool[seq_along(lv)], lv)
}
lib_cols <- distinct_cols(df$lib)

## ── Top row: clusters in each space ───────────────────────────────────────
cluster_panel <- function(x, y, colour, title) {
  cols <- distinct_cols(df[[colour]])
  labs <- df %>% group_by(lab = .data[[colour]]) %>%
    summarise(x = median(.data[[x]]), y = median(.data[[y]]), .groups = "drop")
  ggplot() +
    geom_point_rast(data = df, aes(.data[[x]], .data[[y]], colour = .data[[colour]]),
                    size = 0.1, alpha = 0.5, stroke = 0, raster.dpi = 600) +
    geom_text_repel(data = labs, aes(x, y, label = lab, colour = lab), inherit.aes = FALSE,
                    fontface = "bold", size = 4.5 / .pt, bg.color = "white", bg.r = 0.12,
                    seed = 1, max.overlaps = Inf, show.legend = FALSE) +
    scale_colour_manual(values = cols, guide = "none") +
    axis_arrows(df, x, y) + ggtitle(title) + theme_umap
}

qual_pal <- c("#4A90D9", "#E05A2B", "#52A552", "#9B6BB5", "#E8A838",
              "#D4636B", "#4DB6AC", "#56B4E9", "#D81B60", "#8C564B")

## ── Timepoint panels, coloured by library ─────────────────────────────────
age_panel <- function(x, y, a, title) {
  sub  <- df %>% filter(age == a)
  lv   <- sort(unique(sub$lib))
  cols <- setNames(qual_pal[seq_along(lv)], lv)
  ggplot(sub, aes(.data[[x]], .data[[y]], colour = lib)) +
    geom_point_rast(size = 0.3, alpha = 0.85, stroke = 0, raster.dpi = 600) +
    scale_colour_manual(values = cols,
                        guide = guide_legend(ncol = 1,
                                             override.aes = list(size = 1.2, alpha = 1))) +
    axis_arrows(sub, x, y) + ggtitle(title) + theme_umap +
    theme(legend.position = "right")
}

p_a <- cluster_panel("b1", "b2", "k_bat", "Batch-corrected (K = 17)")
p_b <- cluster_panel("l1", "l2", "k_lib", "Library-corrected (K = 17)")

row_bat <- lapply(ages_show, function(a) age_panel("b1", "b2", a, paste0("t", a)))
row_lib <- lapply(ages_show, function(a) age_panel("l1", "l2", a, paste0("t", a)))

design <- "
AB#
CDE
FGH
"
p <- p_a + p_b + row_bat[[1]] + row_bat[[2]] + row_bat[[3]] +
  row_lib[[1]] + row_lib[[2]] + row_lib[[3]] +
  plot_layout(design = design) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 6, face = "bold"))

ggsave(out_file, p, width = 180, height = 150, units = "mm",
       device = svglite::svglite, fix_text_size = FALSE)
