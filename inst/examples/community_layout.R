# A complete example: a network with communities, laid out with ForceAtlas2
# and saved as a 16:9 picture with ragg.
#
# Run it with:
#   source(system.file("examples", "community_layout.R", package = "forceatlas2r"))

library(tidygraph)
library(ggraph)
library(forceatlas2r)

# ---- 1. A network with 30 communities of uneven sizes ------------------------

set.seed(42)
n_communities <- 30
sizes <- round(rlnorm(n_communities, meanlog = log(600), sdlog = 0.6))

# About 10 neighbours per node inside its community and 3 outside.
pref <- matrix(3 / sum(sizes), n_communities, n_communities)
diag(pref) <- 10 / sizes

graph <- play_blocks(sum(sizes), sizes, pref, directed = FALSE) %>%
  mutate(community = factor(rep(seq_len(n_communities), sizes))) %>%
  # keep the largest connected component, as is usual before drawing a graph
  filter(group_components() == 1)

graph
#> # A tbl_graph: 24109 nodes and 154712 edges

# ---- 2. The layout ----------------------------------------------------------

# LinLog mode separates communities clearly; stop_tolerance stops the layout
# once it has settled, `iterations` being then a maximum.
if (any(gpu_devices()$type == "GPU")) {
  graph <- forceatlas2_large(graph, iterations = 3000, linlog = TRUE,
                             stop_tolerance = 0.001)
} else {
  graph <- forceatlas2(graph, iterations = 3000, linlog = TRUE,
                       stop_tolerance = 0.001,
                       threads = max(1, parallel::detectCores() - 1))
}

# ---- 3. The picture ---------------------------------------------------------

p <- ggraph(graph, layout = "manual", x = x, y = y) +
  geom_edge_link0(edge_colour = "grey50", edge_alpha = 0.04,
                  edge_width = 0.15) +
  geom_node_point(aes(colour = community), size = 0.6, stroke = 0,
                  show.legend = FALSE) +
  coord_fixed() +
  theme_void() +
  theme(plot.background = element_rect(fill = "white", colour = NA))

# ragg draws far faster than the default PNG device of Windows, and gives
# better looking pictures everywhere.
file <- file.path(tempdir(), "communities.png")  # e.g. "D:/communities.png"
ggsave(file, p, device = ragg::agg_png, width = 16, height = 9, units = "in",
       dpi = 300, bg = "white")
file
