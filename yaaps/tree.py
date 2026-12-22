"""
Neighbour tree of an octree mesh, or of a 2D slice through one.

Dumps written without ghost zones leave a gap of one cell between the cell
centres of adjacent meshblocks, so nothing can be interpolated there from a
single block. :class:`BlockTree` closes the gap: it finds every block's
neighbours from the logical locations stored in the dump (one dict lookup
each, no geometric search), synthesises ghost layers from them, and locates
the block that owns a point by descending the refinement levels. It works in
any number of dimensions; the number of coordinate arrays sets it.
"""

from itertools import product

import numpy as np

_BITS = 21  # per axis when a logical location is packed into one sortable int64


def _slab(d: int, n: int, ng: int) -> np.ndarray:
    """Block-local cell indices of the ghost slab on side `d` (-1, 0, +1) of an axis."""
    return np.arange(-ng, 0) if d < 0 else np.arange(n, n + ng) if d > 0 else np.arange(n)


class BlockTree:
    """
    Neighbour lookup, ghost-zone synthesis and point location for one dump.

    Args:
        lloc: (n_mb, nd) logical locations of the blocks along the sampled
            axes, counted at each block's own level.
        levels: (n_mb,) refinement level of each block (0 = root grid).
        *coords: nd arrays (n_mb, n) of cell-centre coordinates, without ghosts.

    The mesh holds one block per logical location, and neighbouring blocks
    differ by at most one level; both are what the codes write.
    """

    def __init__(self, lloc: np.ndarray, levels: np.ndarray, *coords: np.ndarray):
        self.lloc = np.asarray(lloc, dtype=np.int64)
        self.levels = np.asarray(levels, dtype=np.int64)
        self.nd = len(coords)
        self.n = tuple(c.shape[1] for c in coords)  # cells per block
        self.index = {
            (lev, *loc): m
            for m, (lev, loc) in enumerate(
                zip(self.levels.tolist(), self.lloc.tolist(), strict=True)
            )
        }
        self._dirs = [d for d in product((-1, 0, 1), repeat=self.nd) if any(d)]
        # domain origin and root-block width per axis, from the first block
        self.origin, self.width = [], []
        for d, c in enumerate(coords):
            h = c[0, 1] - c[0, 0]
            w = h * c.shape[1]
            self.origin.append(c[0, 0] - 0.5 * h - self.lloc[0, d] * w)
            self.width.append(w * 2.0 ** self.levels[0])
        # per level: sorted packed locations and the blocks they belong to
        self._by_level = {}
        for lev in np.unique(self.levels):
            mbs = np.flatnonzero(self.levels == lev)
            keys = self._pack(self.lloc[mbs].T)
            order = np.argsort(keys)
            self._by_level[int(lev)] = (keys[order], mbs[order])

    @staticmethod
    def _pack(loc) -> np.ndarray:
        """Pack one logical location per point (one integer array per axis) into an int64."""
        key = loc[0]
        for i in loc[1:]:
            key = (key << _BITS) + i
        return key

    def locate(self, *points: np.ndarray) -> np.ndarray:
        """
        Return the index of the block containing each point (-1 outside the mesh).

        Takes one coordinate array per axis: ``locate(xp, yp)`` on a slice,
        ``locate(xp, yp, zp)`` in 3D.
        """
        owner = np.full(points[0].shape, -1, dtype=np.int64)
        for lev, (keys, mbs) in self._by_level.items():
            scale = 2.0**lev
            loc = [
                np.floor((p - o) * scale / w).astype(np.int64)
                for p, o, w in zip(points, self.origin, self.width, strict=True)
            ]
            key = self._pack(loc)
            pos = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
            hit = keys[pos] == key
            for i in loc:  # a location off the mesh must not alias a packed key
                hit &= (i >= 0) & (i < 1 << _BITS)
            owner[hit] = mbs[pos[hit]]
        return owner

    @staticmethod
    def pad_coords(x: np.ndarray, ng: int) -> np.ndarray:
        """Extend (n_mb, n) cell-centre coordinates by `ng` cells on both sides."""
        h = (x[:, 1] - x[:, 0])[:, None]
        k = np.arange(1, ng + 1)
        return np.concatenate((x[:, :1] - h * k[::-1], x, x[:, -1:] + h * k), axis=1)

    def pad(self, data: np.ndarray, ng: int = 1, blocks: np.ndarray | None = None) -> np.ndarray:
        """
        Return (n_mb, n1, ..) block data with `ng` ghost layers added per side.

        Ghost cells are copied from a neighbour on the same level, averaged
        from a finer one, and interpolated linearly from a coarser one. All
        three are exact for a linear field. Cells beyond the domain boundary
        repeat the edge value.

        With `blocks` only those blocks are padded (``ng = 1`` only), and the
        rows of the result follow `blocks`. The result is the same as the
        corresponding rows of the full pad.
        """
        n, nd = data.shape[1:], self.nd
        if any(k % 2 for k in n) or 2 * ng > min(n):
            raise ValueError(f"Cannot build {ng} ghost layers for {'x'.join(map(str, n))} blocks")
        if blocks is None:
            sel = np.arange(len(data))
            wanted = None
        else:
            if ng != 1:
                # a second layer reaches coarse ghosts that are themselves interpolated
                raise ValueError("A subset of blocks can only be padded with ng = 1")
            # a block interpolates in the padded array of a coarser neighbour, so
            # those are padded too. Their ghosts under a requested block come from
            # blocks on their own level or finer, so that they need no coarser
            # neighbour themselves and the recursion stops after one step.
            wanted = set(np.asarray(blocks).tolist())
            extra = set()
            for m in wanted:
                lev, loc = int(self.levels[m]), self.lloc[m].tolist()
                for d in self._dirs:
                    q = self.index.get(
                        (lev - 1, *((i + k) >> 1 for i, k in zip(loc, d, strict=True)))
                    )
                    if q is not None:
                        extra.add(q)
            sel = np.array(sorted(wanted | extra), dtype=np.int64)
        row = {m: r for r, m in enumerate(sel.tolist())}
        out = np.pad(
            data if blocks is None else data[sel], ((0, 0),) + ((ng, ng),) * nd, mode="edge"
        )
        # per direction: ghost slab indices, where they sit in the padded block,
        # and the cells of a same-level neighbour that fill them
        slabs = []
        for d in self._dirs:
            s = [_slab(dk, nk, ng) for dk, nk in zip(d, n, strict=True)]
            dst = tuple(slice(sk[0] + ng, sk[-1] + ng + 1) for sk in s)
            same = np.ix_(*(sk - dk * nk for sk, dk, nk in zip(s, d, n, strict=True)))
            slabs.append((d, s, dst, same))
        mean_axes = tuple(range(1, 2 * nd, 2))
        # coarse blocks first: a fine block interpolates in the finished
        # padded array of its coarser neighbour
        # ponytail: Python loop over blocks x 3^nd-1 directions (~15 us each);
        # group the blocks per direction and case if a plane through >1e4
        # blocks gets slow
        for m in sel[np.argsort(self.levels[sel], kind="stable")].tolist():
            lev = int(self.levels[m])
            loc = self.lloc[m].tolist()
            for d, s, dst_sl, same in slabs:
                dst = out[(row[m], *dst_sl)]
                nb = [i + k for i, k in zip(loc, d, strict=True)]
                if (q := self.index.get((lev, *nb))) is not None:
                    dst[:] = data[q][same]
                    continue
                # cell indices counted over the whole level
                g = [i * nk + sk for i, nk, sk in zip(loc, n, s, strict=True)]
                ql = [k >> 1 for k in nb]
                if (q := self.index.get((lev - 1, *ql))) is not None:
                    if wanted is not None and m not in wanted:
                        continue
                    # this cell's centre sits a quarter coarse cell off a coarse
                    # centre: blend that cell (3/4) with the next one towards the
                    # ghost (1/4), one axis after the other
                    lo = [
                        ((gk - 1) >> 1) - qk * nk + ng for gk, qk, nk in zip(g, ql, n, strict=True)
                    ]
                    v = out[row[q]][np.ix_(*(np.concatenate((lk, lk + 1)) for lk in lo))]
                    for ax in reversed(range(nd)):
                        w = np.where(g[ax] % 2, 0.25, 0.75).reshape(
                            [-1 if k == ax else 1 for k in range(nd)]
                        )
                        a, b = np.split(v, 2, axis=ax)
                        v = (1 - w) * a + w * b
                    dst[:] = v
                    continue
                # finer neighbours: average their 2^nd cells under each ghost cell
                f = [2 * gk // nk for gk, nk in zip(g, n, strict=True)]
                for qf in product(*(np.unique(fk).tolist() for fk in f)):
                    if (q := self.index.get((lev + 1, *qf))) is None:
                        continue
                    c = [np.flatnonzero(fk == qk) for fk, qk in zip(f, qf, strict=True)]
                    fine = data[q][
                        tuple(
                            slice(2 * gk[ck[0]] - qk * nk, 2 * gk[ck[0]] - qk * nk + 2 * len(ck))
                            for gk, ck, qk, nk in zip(g, c, qf, n, strict=True)
                        )
                    ]
                    shape = [k for ck in c for k in (len(ck), 2)]
                    dst[np.ix_(*c)] = fine.reshape(shape).mean(mean_axes)
        return out if blocks is None else out[[row[m] for m in np.asarray(blocks).tolist()]]

    def interp(self, data: np.ndarray, points: np.ndarray, log: bool = False) -> np.ndarray:
        """
        Interpolate (n_mb, n1, ..) block data linearly at `points` (..., nd).

        Each point takes the 2^nd cell centres around it in the block that owns
        it, padded by one ghost layer. Only the blocks that own a point are
        padded. Points outside the mesh give NaN.

        With `log` the logarithm of the data is interpolated, which keeps a
        steep edge (a stellar surface on coarse cells) from bleeding a cell
        outwards. Points with a cell that is not positive stay linear.
        """
        points = np.asarray(points, dtype=np.float64)
        shape = points.shape[:-1]
        pts = points.reshape(-1, self.nd).T
        owner = self.locate(*pts)
        found = owner >= 0
        owner = owner[found]
        values = np.full(found.shape, np.nan)
        if not len(owner):
            return values.reshape(shape)
        blocks = np.unique(owner)
        padded = self.pad(data, 1, blocks)
        rows = np.searchsorted(blocks, owner)
        scale = 2.0 ** self.levels[owner]
        cell, frac = [], []
        for d in range(self.nd):
            # index in the padded block, from the geometry alone: cell k has its
            # centre at k + 1/2 cells from the block's lower edge and sits at k + 1
            n = self.n[d]
            c = ((pts[d][found] - self.origin[d]) * scale / self.width[d] - self.lloc[owner, d]) * n
            c += 0.5
            i = np.clip(np.floor(c).astype(np.int64), 0, n)
            cell.append(i)
            frac.append(c - i)
        val, logval = 0.0, 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            for corner in product((0, 1), repeat=self.nd):
                w = 1.0
                for o, t in zip(corner, frac, strict=True):
                    w = w * (t if o else 1 - t)
                v = padded[(rows, *(i + o for i, o in zip(cell, corner, strict=True)))]
                val = val + w * v
                if log:
                    logval = logval + w * np.log(v)
        if log:
            val = np.where(np.isfinite(logval), np.exp(logval), val)
        values[found] = val
        return values.reshape(shape)
