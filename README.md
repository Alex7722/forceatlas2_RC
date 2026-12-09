# forceatlas2r

ForceAtlas2, the graph layout algorithm of [Gephi](https://gephi.org), for R,
on the CPU or on a graphics card.

![A network of 30 communities laid out with forceatlas2r](man/figures/README-communities.png)

* **Fast**: written in C, with the Barnes-Hut approximation and
  multithreading on the CPU, and two GPU versions. On an RTX 4090, a graph of
  one million nodes and five million edges is laid out in about 5 seconds.
* **Light**: the only dependency is igraph (which tidygraph already requires).
  No Java, no Rcpp, no CUDA toolkit, no system library: the GPU is driven
  through OpenCL, which comes with the graphics card driver.
* **Tidy**: `forceatlas2()` takes a `tbl_graph` and returns it with `x` and `y`
  columns added to the node table.
* **Faithful**: the forces, the adaptive speed and the settings are those of
  Gephi's reference implementation.

## Installation

```r
remotes::install_github("Alex7722/forceatlas2_RC")
```

The package contains C code, so installing it from source needs a C compiler:
[Rtools](https://cran.r-project.org/bin/windows/Rtools/) on Windows, the Xcode
command line tools on macOS (`xcode-select --install`), `r-base-dev` or the
equivalent on Linux. The GPU functions need nothing more than an up-to-date
graphics driver.

<details>
<summary>Windows: "cannot remove earlier installation, is it in use?"</summary>

An R process still has the previous version loaded, so Windows refuses to
replace it. Close RStudio, end every `rsession.exe`, `R.exe`, `Rterm.exe` and
`Rscript.exe` left in the Task Manager, then, in a plain R console (not
RStudio):

```r
lib <- dirname(find.package("forceatlas2r"))
unlink(file.path(lib, "forceatlas2r"), recursive = TRUE)
unlink(list.files(lib, "^00LOCK", full.names = TRUE), recursive = TRUE)
remotes::install_github("Alex7722/forceatlas2_RC")
```
</details>

## Quick start

```r
library(tidygraph)
library(forceatlas2r)

set.seed(1)          # the test graph and the starting positions are random
graph <- play_islands(n_islands = 5, size_islands = 30, p_within = 0.3,
                      m_between = 2)

graph <- graph %>% forceatlas2()
graph
#> # A tbl_graph: 150 nodes and 661 edges
#> #
#> # Node Data: 150 x 2 (active)
#>        x     y
#>    <dbl> <dbl>
#>  1 -35.8   172.
#>  2 -30.7   211.
#> ...
```

The coordinates are ordinary node columns, usable by any plotting tool. With
ggraph:

```r
library(ggraph)

ggraph(graph, layout = "manual", x = x, y = y) +
  geom_edge_link(alpha = 0.2) +
  geom_node_point()

# or let ggraph call the layout itself
ggraph(graph, layout = forceatlas2, linlog = TRUE) +
  geom_edge_link(alpha = 0.2) +
  geom_node_point()
```

`layout_forceatlas2()` returns the coordinates as a matrix instead, like
igraph's own layout functions:

```r
g <- igraph::sample_pa(500, directed = FALSE)
plot(g, layout = layout_forceatlas2(g), vertex.size = 2, vertex.label = NA)
```

## A complete example

A network with 30 communities of uneven sizes, laid out in LinLog mode until
it has settled, on the GPU if there is one, and saved as a 16:9 picture with
[ragg](https://ragg.r-lib.org). This is the code of the picture at the top of
this page; it is also installed with the package:
`source(system.file("examples", "community_layout.R", package = "forceatlas2r"))`.

```r
library(tidygraph)
library(ggraph)
library(forceatlas2r)

# 1. A network with 30 communities of uneven sizes
set.seed(42)
n_communities <- 30
sizes <- round(rlnorm(n_communities, meanlog = log(600), sdlog = 0.6))

# About 10 neighbours per node inside its community and 3 outside.
pref <- matrix(3 / sum(sizes), n_communities, n_communities)
diag(pref) <- 10 / sizes

graph <- play_blocks(sum(sizes), sizes, pref, directed = FALSE) %>%
  mutate(community = factor(rep(seq_len(n_communities), sizes))) %>%
  filter(group_components() == 1)      # keep the largest connected component
#> 24,109 nodes and 154,712 edges

# 2. The layout: LinLog separates communities clearly, and stop_tolerance
#    stops once the layout has settled (iterations is then a maximum)
if (any(gpu_devices()$type == "GPU")) {
  graph <- forceatlas2_large(graph, iterations = 3000, linlog = TRUE,
                             stop_tolerance = 0.001)
} else {
  graph <- forceatlas2(graph, iterations = 3000, linlog = TRUE,
                       stop_tolerance = 0.001,
                       threads = max(1, parallel::detectCores() - 1))
}

# 3. The picture
p <- ggraph(graph, layout = "manual", x = x, y = y) +
  geom_edge_link0(edge_colour = "grey50", edge_alpha = 0.04,
                  edge_width = 0.15) +
  geom_node_point(aes(colour = community), size = 0.6, stroke = 0,
                  show.legend = FALSE) +
  coord_fixed() +
  theme_void() +
  theme(plot.background = element_rect(fill = "white", colour = NA))

# ragg is much faster than the default PNG device of Windows
ggsave("communities.png", p, device = ragg::agg_png,
       width = 16, height = 9, units = "in", dpi = 300, bg = "white")
```

## Which function?

| | Repulsion | Tree | Same layout as `forceatlas2()` | For |
|:--|:--|:--|:--|:--|
| `forceatlas2()` | CPU | CPU | — | any graph, no GPU needed |
| `forceatlas2_gpu()` | GPU | CPU | yes, in double precision | up to ~100,000 nodes |
| `forceatlas2_large()` | GPU | GPU | no (same quality) | 100,000 nodes and more |

Each has a `layout_*()` counterpart returning a matrix. Time for 1,000
iterations, measured on an RTX 4090 with a Ryzen 7 7800X3D, on graphs with
communities (about 5 edges per node):

| Nodes | `forceatlas2_gpu()` | `forceatlas2_large()` |
|--:|--:|--:|
| 10,000 | 1.7 s | 0.5 s |
| 100,000 | 6.4 s | 0.8 s |
| 1,000,000 | 53 s | 5.9 s |

With `linlog = TRUE` and `stop_tolerance = 0.001`, the one-million-node graph
stopped after 620 iterations, in 4.4 seconds.

## Communities, and knowing when to stop

In the default mode, large graphs tend to come out as one dense disc in which
communities overlap. **LinLog mode** (`linlog = TRUE`) separates them far more
clearly. When it starts from random positions, its first 30 iterations use
the default (linear) attraction, which groups neighbours quickly: it then
needs about half as many iterations.

Rather than guessing the number of iterations, use **`stop_tolerance`**: every
10 iterations, the movement of the nodes is measured relative to the size of
the layout, and the layout stops once it stays below the tolerance.
`iterations` then becomes a maximum. 0.001 gives a settled layout; 0.0005 a
more polished one. The `layout_*()` functions report what happened:

```r
xy <- layout_forceatlas2_large(g, iterations = 3000, linlog = TRUE,
                               stop_tolerance = 0.001)
attr(xy, "iterations")   # number of iterations run
attr(xy, "movement")     # movement measured every 10 iterations
```

## Settings

The arguments are Gephi's settings, with the same defaults:

| Gephi                  | forceatlas2r            | Default                           |
|:-----------------------|:------------------------|:----------------------------------|
| (number of steps)      | `iterations`            | 1000                              |
| —                      | `stop_tolerance`        | `NULL` (run all the iterations)   |
| Scaling                | `scaling_ratio`         | 10 below 100 nodes, 2 otherwise   |
| Gravity                | `gravity`               | 1                                 |
| Stronger Gravity       | `strong_gravity`        | `FALSE`                           |
| LinLog mode            | `linlog`                | `FALSE`                           |
| Dissuade Hubs          | `dissuade_hubs`         | `FALSE`                           |
| Prevent Overlap        | `prevent_overlap`, `node_size` | `FALSE`, 1                 |
| Edge Weight Influence  | `edge_weight_influence` | 1                                 |
| Normalize edge weights | `normalize_weights`     | `FALSE`                           |
| Inverted edge weights  | `invert_weights`        | `FALSE`                           |
| Tolerance (speed)      | `jitter_tolerance`      | 1                                 |
| Approximate Repulsion  | `barnes_hut`            | from 1,000 nodes (10,000 on GPU)  |
| Approximation          | `theta`                 | 1.2                               |
| Threads number         | `threads`               | 1                                 |

Edge weights are taken from the `weight` edge column when there is one; use
`weights = "other_column"` to pick another column or `weights = NA` to ignore
them.

A layout can be continued or refined by starting from the stored
coordinates, for instance to remove overlaps once it has settled, and some
nodes can be pinned in place:

```r
graph <- graph %>%
  forceatlas2() %>%
  forceatlas2(init = c("x", "y"), iterations = 200,
              prevent_overlap = TRUE, node_size = 2)

graph %>%
  mutate(pinned = centrality_degree() > 20) %>%
  forceatlas2(init = c("x", "y"), fixed = "pinned")
```

## Using a graphics card

```r
gpu_devices()      # the OpenCL devices found, NVIDIA cards first
```

The GPU is driven through OpenCL, which is installed with the graphics card
driver: there is nothing else to install, and the package builds without it
(the OpenCL library is only looked up when a GPU layout is requested).
NVIDIA cards are the target, on Windows and Linux; other cards that provide
OpenCL should work too. Use `device` to choose among several devices.

* **`forceatlas2_gpu()`** computes the repulsion on the GPU (every pair of
  nodes below 10,000 nodes, the Barnes-Hut tree above) and the rest on the
  CPU. Set `threads` to the number of cores: for large graphs, the CPU part
  is what limits the speed.
* **`forceatlas2_large()`** sends the graph to the card once and runs every
  step of every iteration there, including the construction of the tree
  (nodes sorted in Morton order, then a binary radix tree). That tree is not
  Gephi's, so the layouts are of the same kind but not identical to those of
  `forceatlas2()`; `theta` has about the same effect on the precision. The
  card needs about 180 bytes of memory per node and 16 per edge.
* Both compute in **single precision** by default, which consumer cards are
  fast at and which is accurate enough for a layout. `precision = "double"`
  makes `forceatlas2_gpu()` give the same layout as the CPU, more slowly.

With `options(forceatlas2r.timings = TRUE)`, the `layout_*()` functions also
report where the time went, in a `"timings"` attribute.

## Differences with Gephi

* Gephi runs the layout until you stop it; here it runs for `iterations`, or
  until it settles with `stop_tolerance`.
* LinLog layouts started from random positions begin with 30 iterations of
  linear attraction.
* In LinLog mode, the edge weights are rescaled to a mean of 1, so that only
  their relative sizes count (with small weights such as similarities,
  Gephi's LinLog gives a uniform disc).
* With the Barnes-Hut approximation, Gephi counts the repulsion between nearby
  nodes twice. This package counts it once, so that the approximation
  converges to the exact computation as `theta` decreases.
* On the CPU, computations are done in double precision (Gephi stores
  positions in single precision).

## References

Jacomy M, Venturini T, Heymann S, Bastian M (2014). ForceAtlas2, a Continuous
Graph Layout Algorithm for Handy Network Visualization Designed for the Gephi
Software. *PLoS ONE* 9(6): e98679. <https://doi.org/10.1371/journal.pone.0098679>

Karras T (2012). Maximizing Parallelism in the Construction of BVHs, Octrees,
and k-d Trees. *High Performance Graphics*, 33-37.

The implementation follows the reference Java implementation distributed with
Gephi (© Gephi Consortium, GPL-3 / CDDL). This package is released under the
GPL (>= 3).
