library(tidyverse)
library(ggplot2)
library(ggdendro)

history_df = read.csv("subbatch_nolib/merge_history_2.csv")


md <- harmony_500g_matrix.su_I@meta.data
map_tab    <- table(K25 = md$K25_run2, K10 = md$K10_run2)
k25_to_k10 <- setNames(colnames(map_tab)[apply(map_tab, 1, which.max)], rownames(map_tab))

hist_k <- history_df %>% filter(K_init == 25)
merges <- hist_k %>% filter(!is.na(merged_pair) & merged_pair != "") %>% arrange(desc(K))

# ── Build the merge tree at top level (so merge_mat etc. are globals) ──────
K_start         <- max(hist_k$K)
K_final_reached <- min(hist_k$K)

elbo_ordered <- hist_k %>% arrange(desc(K)) %>% pull(elbo_score)
elbo_drops   <- pmax(-diff(elbo_ordered), 0)

# (dummy-padding block from above goes here, operating on `merges`)

heights   <- cummax(cumsum(elbo_drops))
n_merges  <- nrow(merges)
merge_mat <- matrix(0L, nrow = n_merges, ncol = 2)

parse_pair <- function(s) as.integer(str_match_all(s, "[0-9]+")[[1]])
active   <- 0:(K_start - 1)
node_map <- setNames(as.list(-(1:K_start)), as.character(0:(K_start - 1)))

for (i in seq_len(n_merges)) {
  pair   <- parse_pair(merges$merged_pair[i])
  j_idx  <- pair[1] + 1L; kk_idx <- pair[2] + 1L
  orig_j  <- as.character(active[j_idx])
  orig_kk <- as.character(active[kk_idx])
  merge_mat[i, 1] <- node_map[[orig_j]]
  merge_mat[i, 2] <- node_map[[orig_kk]]
  node_map[[orig_j]]  <- i
  node_map[[orig_kk]] <- NULL
  active <- active[-kk_idx]
}

get_leaves <- function(node) {
  if (node < 0) return(-node)
  c(get_leaves(merge_mat[node, 1]), get_leaves(merge_mat[node, 2]))
}
leaf_order <- get_leaves(n_merges)
leaf_y     <- setNames(seq_along(leaf_order), as.character(leaf_order))

node_x <- heights
node_y <- numeric(n_merges)
get_node_y <- function(node) if (node < 0) leaf_y[as.character(-node)] else node_y[node]
for (i in seq_len(n_merges)) {
  node_y[i] <- mean(c(get_node_y(merge_mat[i, 1]), get_node_y(merge_mat[i, 2])))
}


# ── Colour segments by cell type ──────────────────────────────────────────────
# For each segment, we need to know which cell type it belongs to.
# Strategy: a segment belongs to a cell type if ALL its descendant leaves
# share the same broad cell type. Internal segments with mixed descendants = grey.

assign_segment_colours <- function(dend_data, cell_type_map, cell_type_colours) {
  
  # ── Assign colours: propagate up if all descendants same type ─────────────
  
  get_descendant_orig_labels <- function(node) {
    if (node < 0) return(as.character(-node - 1))
    c(get_descendant_orig_labels(merge_mat[node, 1]),
      get_descendant_orig_labels(merge_mat[node, 2]))
  }
  
  # Pre-compute for all nodes upfront and store in a named list
  node_types <- list()
  
  # Leaves first
  for (i in 1:K_start) {
    orig_label <- as.character(i - 1)   # 0-indexed
    node_types[[as.character(-i)]] <- cell_type_map[[orig_label]]
  }
  
  # Internal nodes — must go in order 1..n_merges so parents see children already computed
  for (i in 1:n_merges) {
    left_type  <- node_types[[as.character(merge_mat[i, 1])]]
    right_type <- node_types[[as.character(merge_mat[i, 2])]]
    if (!is.na(left_type) && !is.na(right_type) && left_type == right_type) {
      node_types[[as.character(i)]] <- left_type
    } else {
      node_types[[as.character(i)]] <- NA_character_
    }
  }
  
  # Rebuild segments with child_node attached
  segs <- list()
  for (i in seq_len(n_merges)) {
    px <- node_x[i]; py <- node_y[i]
    for (side in 1:2) {
      child <- merge_mat[i, side]
      if (child < 0) {
        cx <- 0; cy <- leaf_y[as.character(-child)]
      } else {
        cx <- node_x[child]; cy <- node_y[child]
      }
      segs[[length(segs) + 1]] <- tibble(
        x = cx, y = cy, xend = px, yend = cy,
        child_node = child
      )
    }
    # Vertical connector at parent x
    child1 <- merge_mat[i, 1]; child2 <- merge_mat[i, 2]
    cy1 <- if (child1 < 0) leaf_y[as.character(-child1)] else node_y[child1]
    cy2 <- if (child2 < 0) leaf_y[as.character(-child2)] else node_y[child2]
    segs[[length(segs) + 1]] <- tibble(
      x = px, y = cy1, xend = px, yend = cy2,
      child_node = i
    )
  }
  
  seg_df <- bind_rows(segs) %>%
    rowwise() %>%
    mutate(
      cell_type  = node_types[[as.character(child_node)]],
      seg_colour = if_else(!is.na(cell_type), unname(cell_type_colours[cell_type]), "#CCCCCC"),
      seg_size   = if_else(!is.na(cell_type), 0.9, 0.35)
    ) %>%
    ungroup()
}

# ── Main plot function ────────────────────────────────────────────────────────
plot_merge_tree <- function(hist_k, cell_type_map, cell_type_colours,
                            K_true = NULL, out_path = "merge_tree.pdf") {
  
  merges <- hist_k %>% filter(!is.na(merged_pair) & merged_pair != "") %>% arrange(desc(K))
  K_start <- max(hist_k$K)
  K_final_reached <- min(hist_k$K)
  
  parse_pair <- function(s) as.integer(str_match_all(s, "[0-9]+")[[1]])
  
  # ── ELBO drop heights ──────────────────────────────────────────────────────
  elbo_ordered <- hist_k %>% arrange(desc(K)) %>% pull(elbo_score)
  elbo_drops   <- -diff(elbo_ordered)
  elbo_drops   <- pmax(elbo_drops, 0)
  
  if (K_final_reached > 1) {
    elbo_drops <- c(elbo_drops, mean(elbo_drops) * 0.1)
    dummy <- tibble(merged_pair = "(0, 1)", delta_criterion = 0, K = 1,
                    K_init = merges$K_init[1])
    for (col in setdiff(names(merges), names(dummy))) dummy[[col]] <- NA
    merges <- bind_rows(merges, dummy[names(merges)])
  }
  
  heights    <- cumsum(elbo_drops)
  heights    <- cummax(heights)
  n_merges   <- nrow(merges)
  merge_mat  <- matrix(0L, nrow = n_merges, ncol = 2)
  
  active   <- 0:(K_start - 1)
  node_map <- setNames(as.list(-(1:K_start)), as.character(0:(K_start - 1)))
  
  for (i in seq_len(n_merges)) {
    pair   <- parse_pair(merges$merged_pair[i])
    j_idx  <- pair[1] + 1L
    kk_idx <- pair[2] + 1L
    orig_j  <- as.character(active[j_idx])
    orig_kk <- as.character(active[kk_idx])
    merge_mat[i, 1] <- node_map[[orig_j]]
    merge_mat[i, 2] <- node_map[[orig_kk]]
    node_map[[orig_j]]  <- i
    node_map[[orig_kk]] <- NULL
    active <- active[-kk_idx]
  }
  
  # ── Assign y positions to leaves (evenly spaced) ──────────────────────────
  # Traverse tree to get leaf order
  get_leaves <- function(node) {
    if (node < 0) return(-node)   # 1-indexed leaf
    c(get_leaves(merge_mat[node, 1]), get_leaves(merge_mat[node, 2]))
  }
  leaf_order <- get_leaves(n_merges)  # leaves in display order
  
  # y position for each leaf (1-indexed, so leaf i -> original label i-1)
  leaf_y <- setNames(seq_along(leaf_order), as.character(leaf_order))
  
  # ── Compute node positions ─────────────────────────────────────────────────
  # Each internal node x = height[i], y = mean of children y positions
  node_y <- numeric(n_merges)
  node_x <- heights   # x = cumulative ELBO drop (horizontal axis)
  
  get_node_y <- function(node) {
    if (node < 0) return(leaf_y[as.character(-node)])
    node_y[node]
  }
  
  for (i in seq_len(n_merges)) {
    node_y[i] <- mean(c(get_node_y(merge_mat[i, 1]),
                        get_node_y(merge_mat[i, 2])))
  }
  
  # ── Build segment data ─────────────────────────────────────────────────────
  # For each merge i, draw:
  #   (a) horizontal line from child x to parent x, at child y
  #   (b) vertical line connecting the two children at parent x
  
  segs <- list()
  
  for (i in seq_len(n_merges)) {
    px <- node_x[i]
    py <- node_y[i]
    
    for (side in 1:2) {
      child <- merge_mat[i, side]
      if (child < 0) {
        cx <- 0
        cy <- leaf_y[as.character(-child)]
      } else {
        cx <- node_x[child]
        cy <- node_y[child]
      }
      # Horizontal segment: child x to parent x, at child y
      segs[[length(segs) + 1]] <- tibble(
        x = cx, y = cy, xend = px, yend = cy,
        leaf_node = if (child < 0) as.character(-child - 1) else NA_character_
      )
    }
    # Vertical segment connecting the two children at parent x
    child1 <- merge_mat[i, 1]; child2 <- merge_mat[i, 2]
    cy1 <- if (child1 < 0) leaf_y[as.character(-child1)] else node_y[child1]
    cy2 <- if (child2 < 0) leaf_y[as.character(-child2)] else node_y[child2]
    segs[[length(segs) + 1]] <- tibble(
      x = px, y = cy1, xend = px, yend = cy2,
      leaf_node = NA_character_
    )
  }
  
  seg_df <- bind_rows(segs)
  
  # ── Assign colours ─────────────────────────────────────────────────────────
  # leaf_node column holds original 0-indexed label for terminal segments
  seg_df <- seg_df %>%
    mutate(
      cell_type  = cell_type_map[leaf_node],
      seg_colour = if_else(!is.na(cell_type),
                           cell_type_colours[cell_type],
                           "#CCCCCC"),
      seg_size   = if_else(!is.na(cell_type), 0.9, 0.35)
    )
  
  # ── Leaf label data ────────────────────────────────────────────────────────
  leaf_label_df <- tibble(
    leaf_1idx  = leaf_order,
    orig_label = as.character(leaf_order - 1),   # back to 0-indexed
    y          = seq_along(leaf_order)
  ) %>%
    mutate(
      cell_type  = cell_type_map[orig_label],
      colour     = cell_type_colours[cell_type],
      # Use cell type name as label, not cluster index
      disp_label = orig_label
    )
  
  # ── K_true cutline height ──────────────────────────────────────────────────
  h_true <- if (!is.null(K_true)) {
    idx <- which(hist_k %>% arrange(desc(K)) %>% pull(K) == K_true)[1]
    if (!is.na(idx) && idx <= length(heights)) heights[idx] else NULL
  } else NULL
  
  # Print merge coordinates for annotation
  merge_coords <- tibble(
    step       = 1:n_merges,
    K_after    = max(hist_k$K) - 1:n_merges,
    x          = node_x,          # ELBO height = horizontal position
    y          = node_y,          # vertical midpoint of the two children
    merged_pair = merges$merged_pair
  ) %>%
    mutate(
      left_orig  = sapply(1:n_merges, function(i) {
        n <- merge_mat[i, 1]
        if (n < 0) as.character(-n - 1) else paste0("node_", n)
      }),
      right_orig = sapply(1:n_merges, function(i) {
        n <- merge_mat[i, 2]
        if (n < 0) as.character(-n - 1) else paste0("node_", n)
      })
    )
  
  print(merge_coords)
  
  
  # ── Plot ───────────────────────────────────────────────────────────────────
  p <- ggplot() +
    # Grey internal segments
    geom_segment(
      data = seg_df %>% filter(is.na(cell_type)),
      aes(x = y, y = x, xend = yend, yend = xend),   # swap x/y and xend/yend
      colour = "gray20", linewidth = 0.2
    ) +
    # Coloured leaf segments
    geom_segment(
      data = seg_df %>% filter(!is.na(cell_type)),
      aes(x = y, y = x, xend = yend, yend = xend, colour = cell_type),
      linewidth = 0.5
    ) +
    scale_colour_manual(
      values = cell_type_colours,
      name   = NULL,
      guide  = guide_legend(override.aes = list(linewidth = 1))
    ) +
    # Leaf labels at the bottom
    geom_text(
      data = leaf_label_df,
      aes(x = y, y = -max(heights) * 0.01, label = disp_label, colour = cell_type),
      vjust  = 1,       # was hjust
      size   = 5.25 / .pt,
      show.legend = FALSE
    ) +
    # K_true cutline — now horizontal
    {if (!is.null(h_true))
      list(
        geom_hline(yintercept = h_true, linetype = "dashed",   # was geom_vline
                   linewidth = 0.1, colour = "gray70"),
        annotate("text", x = K_start - 0.3, y = h_true,
                 label =  paste0("K = ", K_true), size = 5.3 / .pt,
                 vjust = -0.5, colour = "gray20")
      )
    } +
    scale_y_continuous(
      name   = "Cumulative ELBO drop",
      expand = expansion(mult = c(0.05, 0.05))
    ) +
    scale_x_continuous(expand = expansion(add = c(0.5, 1.0))) +
    theme_classic(base_size = 5.5) +
    theme(
      axis.title.x  = element_blank(),
      axis.text.x   = element_blank(),
      axis.ticks.x  = element_blank(),
      axis.line.x   = element_blank(),
      legend.position = "right",
      legend.text     = element_text(size = 5.8),
      legend.key.size = unit(0.25, "cm")
    )
  
  ggsave(out_path, plot = p, width = 70, height = 62,
         units = "mm", dpi = 300, device = cairo_pdf)
  p
}

K_from <- 17
hist_sub <- hist_k %>%
  filter(K <= K_from) %>%
  mutate(merged_pair = ifelse(K == K_from, NA, merged_pair))

map_tab    <- table(K17 = md$K17_run2, K10 = md$K10_run2)
k17_to_k10 <- setNames(colnames(map_tab)[apply(map_tab, 1, which.max)], rownames(map_tab))

# ── Run ───────────────────────────────────────────────────────────────────────
p <- plot_merge_tree(
  hist_k            = hist_sub,
  cell_type_map = k17_to_k10, 
  cell_type_colours = cl_cols,
  K_true            = 10,
  out_path          = "merge_tree_larger.pdf"
)