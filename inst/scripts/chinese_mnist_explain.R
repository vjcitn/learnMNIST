# Explaining the tuned Chinese MNIST CNN.
#
# Run from inst/scripts. It needs fit, X, y, meta, chars, dev_idx, test_idx,
# to_images and pick_device from caret_demo.R; if they are not in the session
# it loads them from all4tune.rda. The network itself comes from best_cnn.pt,
# because torch objects do not survive save() and load().
#
# Writes PNG files into ./explain/ :
#   filters.png        first-layer 3x3 filters
#   blocks1.png        block-1 feature maps for one example
#   maps_*.png         input / saliency / occlusion / CAM per character
#   pca.png            PCA of the pooled embedding (by character, by writer, scree)
#   centroids.png      hierarchical clustering of class centroids in embedding space
#   ablation.png       test accuracy lost when each final channel is zeroed

library(torch)
if (!exists("fit")) load("all4tune.rda")
dir.create("explain", showWarnings = FALSE)

USE_CJK <- FALSE       # TRUE labels plots with the characters, if your fonts have them
lab <- if (USE_CJK) chars else as.character(meta$value[match(1:15, meta$code)])

dev   <- pick_device()
net   <- torch_load("best_cnn.pt")$to(device = dev)
depth <- fit$bestTune$depth
net$eval()
cat("Best config:\n"); print(fit$bestTune)

# layer index map: blocks 1..depth | pool depth+1 | flatten +2 | dropout +3 | linear +4
run_blocks <- function(x, upto) { for (i in seq_len(upto)) x <- net[[i]](x); x }
lin <- net[[depth + 4]]

# ---- small plotting helpers --------------------------------------------------
show <- function(m, col = gray.colors(64, rev = TRUE), zlim = NULL, main = "", cex.main = 0.8) {
  if (is.null(zlim)) zlim <- range(m)
  image(t(m)[, nrow(m):1], col = col, zlim = zlim, axes = FALSE, asp = 1)
  title(main = main, cex.main = cex.main, line = 0.2)
}
div_cols <- hcl.colors(41, "Blue-Red 3")
up64 <- function(m) {
  t_ <- torch_tensor(m, dtype = torch_float())$view(c(1, 1, nrow(m), ncol(m)))
  as.matrix(nnf_interpolate(t_, size = c(64, 64), mode = "bilinear",
                            align_corners = FALSE)$squeeze())
}
img_of <- function(i) to_images(X[i, , drop = FALSE])$to(device = dev)  # 1x1x64x64

# ---- 1. first-layer filters ----------------------------------------------------
w <- as.array(net[[1]][[1]]$weight$cpu())            # width x 1 x 3 x 3
nf <- dim(w)[1]
png("explain/filters.png", width = 1200, height = 120 * ceiling(nf / 8) + 80, res = 120)
par(mfrow = c(ceiling(nf / 8), 8), mar = c(0.5, 0.5, 1.2, 0.5))
for (f in seq_len(nf)) {
  m <- w[f, 1, , ]; mx <- max(abs(m))
  show(m, col = div_cols, zlim = c(-mx, mx), main = paste("f", f))
}
dev.off()

# ---- choose one test example per character ------------------------------------
yi <- as.integer(y)
ex <- sapply(1:15, function(k) test_idx[which(yi[test_idx] == k)[1]])

# ---- 2. block-1 feature maps for one example ----------------------------------
xi <- img_of(ex[2])
f1 <- as.array(with_no_grad(net[[1]](xi))$cpu())     # 1 x width x 32 x 32
nshow <- min(dim(f1)[2], 16)
png("explain/blocks1.png", width = 1200, height = 500, res = 120)
par(mfrow = c(2, 9), mar = c(0.5, 0.5, 1.2, 0.5))
show(as.matrix(xi$squeeze()$cpu()), main = paste("input:", lab[yi[ex[2]]]))
for (ch in seq_len(nshow)) show(f1[1, ch, , ], main = paste("ch", ch))
dev.off()

# ---- 3. per-image attribution maps ---------------------------------------------
saliency <- function(xi, k) {
  x <- xi$clone()$detach()$requires_grad_(TRUE)
  net(x)[1, k]$backward()
  as.matrix(x$grad$abs()$squeeze()$cpu())
}
occlusion <- function(xi, k, size = 8, stride = 4) {
  starts <- seq(1, 64 - size + 1, by = stride); n <- length(starts)
  bg <- xi$max()$item()                               # background: strokes are low
  batch <- xi$expand(c(n * n, -1, -1, -1))$clone()
  idx <- 0
  for (r in starts) for (cc in starts) {
    idx <- idx + 1
    batch[idx, 1, r:(r + size - 1), cc:(cc + size - 1)] <- bg
  }
  p0 <- with_no_grad(nnf_softmax(net(xi), dim = 2)[1, k])$item()
  p  <- as.numeric(as.array(with_no_grad(nnf_softmax(net(batch), dim = 2)[, k])$cpu()))
  up64(matrix(p0 - p, n, n, byrow = TRUE))           # probability lost when region hidden
}
cam_map <- function(xi, k) {                          # exact: GAP followed by one linear layer
  with_no_grad({
    f <- run_blocks(xi, depth)$squeeze(1)             # C x h x w
    wk <- lin$weight[k, ]$view(c(-1, 1, 1))
    cam <- (f * wk)$sum(dim = 1)
  })
  up64(as.matrix(cam$cpu()))
}

for (page in 1:3) {
  ks <- ((page - 1) * 5 + 1):(page * 5)
  png(sprintf("explain/maps_%d.png", page), width = 1000, height = 1250, res = 120)
  par(mfrow = c(5, 4), mar = c(0.3, 0.3, 1.4, 0.3))
  for (k in ks) {
    xi <- img_of(ex[k])
    pr <- as.numeric(as.array(with_no_grad(nnf_softmax(net(xi), dim = 2))$cpu()))
    show(as.matrix(xi$squeeze()$cpu()),
         main = sprintf("%s  (p=%.2f, pred %s)", lab[k], pr[k], lab[which.max(pr)]))
    show(saliency(xi, k), col = hcl.colors(41, "YlOrRd", rev = TRUE), main = "saliency")
    show(occlusion(xi, k), col = hcl.colors(41, "YlOrRd", rev = TRUE), main = "occlusion")
    cm <- cam_map(xi, k); mx <- max(abs(cm))
    show(cm, col = div_cols, zlim = c(-mx, mx), main = "CAM")
  }
  dev.off()
}

# ---- 4. embedding (pooled vector before the final linear layer) ---------------
embed <- function(Xm) {
  starts <- seq(1, nrow(Xm), by = 512)
  out <- vector("list", length(starts))
  with_no_grad({
    for (i in seq_along(starts)) {
      s <- starts[i]; e <- min(s + 511, nrow(Xm))
      f <- run_blocks(to_images(Xm[s:e, , drop = FALSE])$to(device = dev), depth)
      out[[i]] <- as.matrix(net[[depth + 1]](f)$flatten(start_dim = 2)$cpu())
    }
  })
  do.call(rbind, out)
}
all_idx <- c(dev_idx, test_idx)
emb <- embed(X[all_idx, ])
is_test <- all_idx %in% test_idx
cls <- yi[all_idx]; wr <- meta$suite_id[all_idx]

W <- as.matrix(lin$weight$cpu()); b <- as.numeric(as.array(lin$bias$cpu()))
logits <- function(E) E %*% t(W) + rep(b, each = nrow(E))
acc <- function(E, idx) mean(max.col(logits(E[idx, , drop = FALSE])) == cls[idx])
cat(sprintf("Sanity: test accuracy recomputed from embedding = %.4f\n", acc(emb, which(is_test))))

pc <- prcomp(emb, center = TRUE, scale. = FALSE)
ve <- pc$sdev^2 / sum(pc$sdev^2)
pal <- as.character(palette.colors(15, "Polychrome 36"))
png("explain/pca.png", width = 1300, height = 1200, res = 120)
par(mfrow = c(2, 2), mar = c(4, 4, 2, 1))
plot(pc$x[, 1], pc$x[, 2], col = pal[cls], pch = ifelse(is_test, 19, 1),
     cex = ifelse(is_test, 0.6, 0.4), main = "PC1 vs PC2 by character (filled = held-out writers)",
     xlab = sprintf("PC1 (%.0f%%)", 100 * ve[1]), ylab = sprintf("PC2 (%.0f%%)", 100 * ve[2]))
legend("topright", legend = lab, col = pal, pch = 19, cex = 0.55, ncol = 3)
plot(pc$x[, 1], pc$x[, 3], col = pal[cls], pch = ifelse(is_test, 19, 1),
     cex = ifelse(is_test, 0.6, 0.4), main = "PC1 vs PC3 by character",
     xlab = sprintf("PC1 (%.0f%%)", 100 * ve[1]), ylab = sprintf("PC3 (%.0f%%)", 100 * ve[3]))
wcol <- hcl.colors(100, "Viridis")[cut(wr, 100, labels = FALSE)]
plot(pc$x[, 1], pc$x[, 2], col = wcol, pch = 16, cex = 0.4,
     main = "PC1 vs PC2 by writer (suite_id) - structure here = writer style",
     xlab = "PC1", ylab = "PC2")
plot(ve[1:min(20, length(ve))], type = "b", xlab = "PC", ylab = "variance explained",
     main = "Scree")
dev.off()

cen <- do.call(rbind, lapply(1:15, function(k) colMeans(emb[cls == k, , drop = FALSE])))
rownames(cen) <- lab
png("explain/centroids.png", width = 900, height = 700, res = 120)
plot(hclust(dist(cen)), main = "Class centroids in embedding space", xlab = "", sub = "")
dev.off()

# ---- 5. channel ablation ------------------------------------------------------
te <- which(is_test); base <- acc(emb, te)
drops <- sapply(seq_len(ncol(emb)), function(ch) {
  E <- emb; E[, ch] <- 0; base - acc(E, te)
})
o <- order(drops, decreasing = TRUE)
png("explain/ablation.png", width = 1100, height = 600, res = 120)
barplot(drops[o], names.arg = o, las = 2, cex.names = 0.5,
        ylab = "test accuracy lost", xlab = "final-block channel (sorted)",
        main = sprintf("Zeroing one channel at a time (baseline %.3f)", base))
dev.off()
cat("Most important channels (accuracy lost):\n")
print(head(data.frame(channel = o, lost = round(drops[o], 4)), 10))
cat("Files written to ./explain/\n")
