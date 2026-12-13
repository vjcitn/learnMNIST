#' two-character numerals built from the 15 Chinese MNIST characters
#' @description Lists the numerals formed by exactly two characters:
#' 11-19, the multiples of ten 20-90, the digits 1-9 followed by the unit for
#' 100, 1000, 10000 or 100000000, and seven compound units.
#' @return data.frame with 60 rows and columns `code` (1 to 60), `value`,
#' `character`, `code_left` and `code_right`; the last two refer to `code`
#' in [cn_mn_meta]
#' @examples
#' head(numeral_pairs())
#' @export
numeral_pairs = function() {
  # codes in cn_mn_meta: 1 is zero, 2:10 are the digits 1:9,
  # 11:15 are the units 10, 100, 1000, 10^4, 10^8
  digits = 2:10
  big = 12:15
  compound = rbind(c(11, 14), c(12, 14), c(13, 14), c(11, 15), c(12, 15),
      c(13, 15), c(14, 15))
  left = c(rep(11, 9), digits[-1], rep(digits, 4), compound[, 1])
  right = c(digits, rep(11, 8), rep(big, each = 9), compound[, 2])
  chars = .char_table()
  lv = chars$value[left]
  rv = chars$value[right]
  # ten followed by a digit adds; every other combination multiplies
  value = ifelse(right <= 10, lv + rv, lv * rv)
  data.frame(code = seq_along(left), value = value,
      character = paste0(chars$character[left], chars$character[right]),
      code_left = as.integer(left), code_right = as.integer(right))
}

# one row per single character, ordered by code
.char_table = function() {
  env = new.env()
  utils::data("cn_mn_meta", package = "learnMNIST", envir = env)
  m = env$cn_mn_meta
  m = m[match(1:15, m$code), c("code", "value", "character")]
  m$value = as.numeric(m$value)
  m
}

#' assign writers to training, validation and test sets
#' @param suite_id integer vector of writer identifiers, 1 to 100
#' @return character vector: "train" (writers 1-70), "valid" (71-85)
#' or "test" (86-100)
#' @examples
#' table(writer_split(1:100))
#' @export
writer_split = function(suite_id) {
  stopifnot(all(suite_id %in% 1:100))
  ifelse(suite_id <= 70, "train", ifelse(suite_id <= 85, "valid", "test"))
}

#' sample the character images that make up two-character numerals
#' @description Both characters of a pair always come from the same writer.
#' With `reuse = TRUE` a drawing may appear in many pairs, though no pair is
#' repeated exactly. With `reuse = FALSE` each drawing appears at most once.
#' The random horizontal gap and vertical shifts are drawn here and stored,
#' so that [compose_pairs()] is deterministic. Call `set.seed()` first for
#' reproducibility.
#' @param split one of "train", "valid", "test"; see [writer_split()]
#' @param n_per_pair number of examples of each numeral
#' @param reuse logical, may a drawing be used more than once
#' @param gap_range smallest and largest number of blank columns between
#' the trimmed characters
#' @param max_shift largest vertical shift, in pixels, of each character
#' @return data.frame with the columns of [cn_mn_meta] (`suite_id`,
#' `sample_id`, `code`, `value`, `character`), followed by `split`,
#' `code_left`, `code_right`, `sample_left`, `sample_right`, `gap`,
#' `shift_left` and `shift_right`. Here `sample_id` numbers the examples of
#' one numeral by one writer.
#' @examples
#' set.seed(1)
#' pp = sample_pairs("test", n_per_pair = 7, reuse = FALSE)
#' head(pp)
#' @export
sample_pairs = function(split = c("train", "valid", "test"), n_per_pair = 7,
    reuse = split == "train", gap_range = c(2, 8), max_shift = 2) {
  split = match.arg(split)
  stopifnot(n_per_pair >= 1, length(gap_range) == 2,
      gap_range[1] >= 0, gap_range[2] >= gap_range[1], max_shift >= 0)
  pairs = numeral_pairs()
  writers = which(writer_split(1:100) == split)
  pick = if (reuse) .pick_with_reuse(pairs, writers, n_per_pair)
         else .pick_once(pairs, writers, n_per_pair)
  n = nrow(pick)
  k = pick$code
  draw = function(lo, hi) lo - 1L + sample.int(hi - lo + 1L, n, replace = TRUE)
  ans = data.frame(
      suite_id = pick$suite_id,
      sample_id = as.integer(stats::ave(seq_len(n), pick$suite_id, k,
          FUN = seq_along)),
      code = k,
      value = pairs$value[k],
      character = pairs$character[k],
      split = rep(split, n),
      code_left = pairs$code_left[k],
      code_right = pairs$code_right[k],
      sample_left = pick$sample_left,
      sample_right = pick$sample_right,
      gap = as.integer(draw(gap_range[1], gap_range[2])),
      shift_left = as.integer(draw(-max_shift, max_shift)),
      shift_right = as.integer(draw(-max_shift, max_shift)))
  ans
}

# distinct (writer, left drawing, right drawing) triples for each numeral
.pick_with_reuse = function(pairs, writers, n_per_pair) {
  nw = length(writers)
  stopifnot(n_per_pair <= 100 * nw)
  picks = vector("list", nrow(pairs))
  for (k in seq_len(nrow(pairs))) {
    id = sample.int(100 * nw, n_per_pair) - 1L
    picks[[k]] = data.frame(code = rep(k, n_per_pair),
        suite_id = writers[id %/% 100L + 1L],
        sample_left = id %% 10L + 1L,
        sample_right = (id %/% 10L) %% 10L + 1L)
  }
  do.call(rbind, picks)
}

# each drawing used at most once: take, for each numeral in turn, the writer
# with the most unused drawings of the two characters it needs
.pick_once = function(pairs, writers, n_per_pair) {
  nw = length(writers)
  pool = matrix(vector("list", nw * 15), nw, 15)
  for (i in seq_along(pool)) pool[[i]] = sample.int(10)
  left_over = matrix(10L, nw, 15)
  n = nrow(pairs) * n_per_pair
  code = suite = sl = sr = integer(n)
  used = matrix(0L, nw, nrow(pairs))
  # numerals made of the most heavily demanded characters go first
  demand = tabulate(c(pairs$code_left, pairs$code_right), 15)
  ord = order(-pmax(demand[pairs$code_left], demand[pairs$code_right]))
  i = 0L
  for (r in seq_len(n_per_pair)) {
    for (k in ord) {
      a = pairs$code_left[k]
      b = pairs$code_right[k]
      room = pmin(left_over[, a], left_over[, b])
      if (max(room) == 0L)
        stop("not enough unused drawings; reduce n_per_pair")
      score = room - 0.1 * used[, k] + stats::runif(nw, 0, 0.05)
      score[room == 0L] = -Inf
      w = which.max(score)
      i = i + 1L
      code[i] = k
      suite[i] = writers[w]
      sl[i] = pool[[w, a]][left_over[w, a]]
      sr[i] = pool[[w, b]][left_over[w, b]]
      left_over[w, a] = left_over[w, a] - 1L
      left_over[w, b] = left_over[w, b] - 1L
      used[w, k] = used[w, k] + 1L
    }
  }
  o = order(code, suite)
  data.frame(code = code[o], suite_id = suite[o], sample_left = sl[o],
      sample_right = sr[o])
}

#' read one character image
#' @param img_dir folder returned by [unpack_imgs()]
#' @param suite_id,sample_id,code identifiers as in [cn_mn_meta]
#' @return 64 x 64 matrix with values in 0 to 1; ink is near 1, background
#' near 0
#' @export
read_char = function(img_dir, suite_id, sample_id, code) {
  jpeg::readJPEG(file.path(img_dir,
      sprintf("input_%d_%d_%d.jpg", suite_id, sample_id, code)))
}

#' remove blank columns from the sides of a character image
#' @description Only columns are removed, so that heights, vertical position
#' and relative character sizes are preserved.
#' @param img matrix as returned by [read_char()]
#' @param threshold pixel value above which a column counts as inked; lowered
#' to half the largest pixel value for very faint drawings
#' @param margin number of columns kept on each side of the ink
#' @return matrix with the same number of rows as `img`
#' @export
trim_columns = function(img, threshold = 0.25, margin = 1) {
  threshold = min(threshold, max(img) / 2)
  inked = which(colSums(img > threshold) > 0)
  if (length(inked) == 0) stop("image is blank")
  keep = max(1, min(inked) - margin):min(ncol(img), max(inked) + margin)
  img[, keep, drop = FALSE]
}

.inked_rows = function(img, threshold = 0.25)
  which(rowSums(img > min(threshold, max(img) / 2)) > 0)

# shift that puts the middle of the ink at the middle of the image
.center_shift = function(img) {
  rows = .inked_rows(img)
  if (length(rows) == 0) return(0)
  round((nrow(img) + 1) / 2 - mean(range(rows)))
}

# move ink up or down, never pushing inked rows off the image
.shift_rows = function(img, shift) {
  rows = .inked_rows(img)
  if (length(rows))
    shift = max(1 - min(rows), min(shift, nrow(img) - max(rows)))
  out = matrix(0, nrow(img), ncol(img))
  from = seq_len(nrow(img))
  to = from + shift
  ok = to >= 1 & to <= nrow(img)
  out[to[ok], ] = img[from[ok], ]
  out
}

#' join two character images side by side
#' @param left,right matrices as returned by [read_char()]
#' @param gap number of blank columns between the trimmed characters
#' @param shift_left,shift_right vertical shifts in pixels, positive is down
#' @param width number of columns of the result
#' @param align "none" keeps each character at the height where it was written;
#' "center" first centres the ink of each character vertically, without
#' rescaling. The shifts are applied after alignment.
#' @return matrix with 64 rows and `width` columns, with attribute
#' `split_col`, the last column before the right-hand character
#' @export
join_chars = function(left, right, gap = 4, shift_left = 0, shift_right = 0,
    width = 128, align = c("none", "center")) {
  align = match.arg(align)
  if (align == "center") {
    shift_left = shift_left + .center_shift(left)
    shift_right = shift_right + .center_shift(right)
  }
  a = trim_columns(.shift_rows(left, shift_left))
  b = trim_columns(.shift_rows(right, shift_right))
  used = ncol(a) + gap + ncol(b)
  if (used > width) stop("characters and gap do not fit; increase width")
  start = (width - used) %/% 2
  out = matrix(0, nrow(a), width)
  out[, start + seq_len(ncol(a))] = a
  out[, start + ncol(a) + gap + seq_len(ncol(b))] = b
  attr(out, "split_col") = as.integer(start + ncol(a) + gap %/% 2)
  out
}

#' build the images described by a table from sample_pairs
#' @param pairs data.frame returned by [sample_pairs()], or some of its rows
#' @param img_dir folder returned by [unpack_imgs()]
#' @param width number of columns of each composed image
#' @param align vertical alignment, see [join_chars()]
#' @return array of dimension `nrow(pairs)` x 64 x `width`, with attribute
#' `split_col` as in [join_chars()]. Each image takes 64 kB; use
#' [write_pairs()] for large tables.
#' @examples
#' thep = unpack_imgs()
#' set.seed(1)
#' pp = sample_pairs("test", n_per_pair = 1)
#' ims = compose_pairs(pp[1:4, ], thep)
#' opar = par(mfrow = c(2, 2), mar = c(1, 1, 2, 1))
#' for (i in 1:4) {
#'   image(t(ims[i, 64:1, ]), col = gray.colors(64, 1, 0), axes = FALSE)
#'   title(pp$value[i])
#' }
#' par(opar)
#' @export
compose_pairs = function(pairs, img_dir, width = 128,
    align = c("none", "center")) {
  align = match.arg(align)
  n = nrow(pairs)
  ans = array(0, c(n, 64, width))
  split_col = integer(n)
  for (i in seq_len(n)) {
    x = .compose_one(pairs[i, ], img_dir, width, align)
    split_col[i] = attr(x, "split_col")
    ans[i, , ] = x
  }
  attr(ans, "split_col") = split_col
  ans
}

.compose_one = function(p, img_dir, width, align) {
  join_chars(
      read_char(img_dir, p$suite_id, p$sample_left, p$code_left),
      read_char(img_dir, p$suite_id, p$sample_right, p$code_right),
      gap = p$gap, shift_left = p$shift_left, shift_right = p$shift_right,
      width = width, align = align)
}

#' write composed images and their annotation to a folder
#' @description Images are named `input_<suite_id>_<sample_id>_<code>.jpg`,
#' as for the single characters, and annotated in `pairs.csv`. Use a separate
#' folder for each split.
#' @inheritParams compose_pairs
#' @param out_dir folder to create; it must not exist
#' @return `pairs`, with added columns `file`, `align` and `split_col`,
#' invisibly
#' @export
write_pairs = function(pairs, img_dir, out_dir, width = 128,
    align = c("none", "center")) {
  align = match.arg(align)
  stopifnot(!file.exists(out_dir), dir.create(out_dir, recursive = TRUE))
  n = nrow(pairs)
  pairs$file = sprintf("input_%d_%d_%d.jpg", pairs$suite_id, pairs$sample_id,
      pairs$code)
  stopifnot(!anyDuplicated(pairs$file))
  pairs$align = rep(align, n)
  split_col = integer(n)
  for (i in seq_len(n)) {
    x = .compose_one(pairs[i, ], img_dir, width, align)
    split_col[i] = attr(x, "split_col")
    attr(x, "split_col") = NULL
    jpeg::writeJPEG(x, file.path(out_dir, pairs$file[i]), quality = 0.95)
  }
  pairs$split_col = split_col
  utils::write.csv(pairs, file.path(out_dir, "pairs.csv"), row.names = FALSE,
      fileEncoding = "UTF-8")
  invisible(pairs)
}

#' write a large training set of composed numeral images
#' @description Samples `n_per_pair` examples of each of the 60 numerals from
#' the training writers (1-70) and writes them to `out_dir`. Drawings are
#' reused across pairs, but no (writer, left drawing, right drawing) triple
#' repeats, so there are at most 7000 examples per numeral. Gaps and small
#' vertical shifts are drawn at random for each pair. About 1.3 kB per image.
#' @param img_dir folder returned by [unpack_imgs()]
#' @param out_dir folder to create; it must not exist
#' @param n_per_pair number of examples of each numeral, at most 7000
#' @param align vertical alignment, see [join_chars()]
#' @param width number of columns of each composed image
#' @param seed if not `NULL`, passed to [set.seed()] before sampling
#' @param ... passed to [sample_pairs()], e.g. `gap_range`, `max_shift`
#' @return invisibly, the table written to `out_dir/pairs.csv`; see
#' [write_pairs()]
#' @examples
#' thep = unpack_imgs()
#' out = tempfile()
#' tr = write_train_pairs(thep, out, n_per_pair = 5, seed = 1)
#' nrow(tr)
#' head(dir(out))
#' @export
write_train_pairs = function(img_dir, out_dir, n_per_pair,
    align = c("center", "none"), width = 128, seed = NULL, ...) {
  align = match.arg(align)
  stopifnot(length(n_per_pair) == 1, n_per_pair >= 1, n_per_pair <= 7000)
  if (!is.null(seed)) set.seed(seed)
  pairs = sample_pairs("train", n_per_pair = n_per_pair, reuse = TRUE, ...)
  write_pairs(pairs, img_dir, out_dir, width = width, align = align)
}

#' build a full train/valid/test dataset of composed numeral images
#' @description Samples pairs for each split with [sample_pairs()] and writes
#' them with [write_pairs()], into `train/`, `valid/` and `test/` subfolders
#' of `out_dir`. Training pairs may reuse drawings; validation and test pairs
#' do not (see [sample_pairs()]).
#' @param img_dir folder returned by [unpack_imgs()]
#' @param out_dir folder to create; it must not exist. Will contain `train/`,
#' `valid/` and `test/` subfolders, each with its own `pairs.csv`
#' @param n_per_pair named integer vector or list with elements `train`,
#' `valid` and `test`, the number of examples of each numeral in that split;
#' `test` must be at most 7 (see [sample_pairs()])
#' @param align vertical alignment, see [join_chars()]
#' @param width number of columns of each composed image
#' @param seed if not `NULL`, passed to [set.seed()] before sampling, for
#' reproducibility
#' @return invisibly, the row-bound `pairs` data.frames of all three splits,
#' with the added columns described in [write_pairs()]
#' @examples
#' thep = unpack_imgs()
#' out = tempfile()
#' pp = build_pair_dataset(thep, out,
#'     n_per_pair = c(train = 4, valid = 2, test = 2), seed = 1)
#' dir(out)
#' table(pp$split)
#' @export
build_pair_dataset = function(img_dir, out_dir,
    n_per_pair = c(train = NA, valid = NA, test = NA),
    align = c("center", "none"), width = 128, seed = NULL) {
  align = match.arg(align)
  splits = c("train", "valid", "test")
  stopifnot(!file.exists(out_dir), dir.create(out_dir, recursive = TRUE),
      all(splits %in% names(n_per_pair)), !anyNA(n_per_pair[splits]),
      n_per_pair["test"] <= 7)
  if (!is.null(seed)) set.seed(seed)
  pieces = vector("list", length(splits))
  for (i in seq_along(splits)) {
    s = splits[i]
    pairs = sample_pairs(s, n_per_pair = n_per_pair[[s]])
    pieces[[i]] = write_pairs(pairs, img_dir, file.path(out_dir, s),
        width = width, align = align)
  }
  invisible(do.call(rbind, pieces))
}
